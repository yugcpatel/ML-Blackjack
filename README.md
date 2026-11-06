# CMPT 310 Reinforcement Learning Group Project
## Custom Blackjack RL Environment & Benchmark (Milestone 1)

This repository contains the custom, high-performance, Gymnasium-compatible Blackjack simulation environment developed for the **CMPT 310 Artificial Intelligence / Reinforcement Learning Project**. 

Milestone 1 delivers a fully modular simulator verified against Gymnasium's official `Blackjack-v1` across **3,000,000 simulated hands** (5 seeds $\times$ 100,000 hands per condition), establishing statistical equivalence and providing an unambiguous API contract for all team members.

---

## 1. Project Architecture & Directory Structure

The codebase has been refactored from a monolithic script into a clean, modular Python package:

```
d:\Study\SFU\Sem_3\CMPT_310\Project\
├── src/
│   ├── baseline_policies.py  # Part 2 hit/stand policies
│   ├── monte_carlo.py        # First-visit Monte Carlo control
│   ├── train.py              # Training and evaluation CLI
│   ├── blackjack_env.py      # Simulator compatibility exports
│   ├── validate_simulator.py # Validation runner
│   ├── test_blackjack.py     # Test suite runner
│   ├── simulator/             # Core environment & Blackjack simulation mechanics
│   │   ├── __init__.py        # Exports BlackjackEnv, Shoe, hand_value, etc.
│   │   ├── card.py            # Card values (1-10), representations, string formatting
│   │   ├── deck.py            # Finite Shoe (1-8 decks) & Infinite draw generator
│   │   ├── rules.py           # S17 dealer logic, usable ace conversion, SAB natural rules, rewards
│   │   └── env.py             # Gymnasium-compatible BlackjackEnv class
│   ├── policies/              # Benchmark agent policies
│   │   ├── __init__.py
│   │   └── baselines.py       # Random (50/50), Dealer-Mimic (HIT<17), Basic Strategy
│   ├── validation/            # Statistical validation suite & trace tools
│   │   ├── __init__.py
│   │   ├── validator.py       # Multi-seed 95% CI evaluator (500k hands/condition)
│   │   └── traces.py          # Sample game traces and edge-case demonstrators
│   └── tests/                 # Unit & regression test suite (pytest)
│       ├── __init__.py
│       ├── conftest.py        # Shared pytest fixtures
│       ├── test_rules.py      # Hand values, aces, soft 17, natural 21s, payouts
│       ├── test_deck.py       # Card counts, penetration, reshuffle, seeding
│       ├── test_env.py        # Gymnasium API contract, observation ranges, bust flow
│       ├── test_baselines.py  # Part 2 policy tests
│       ├── test_monte_carlo.py # MC, persistence, CLI, and integration tests
│       └── test_parity.py     # Statistical parity with Gymnasium Blackjack-v1
├── test_results/              # Validation reports & experimental logs
│   └── milestone1_person1_deliverables.md  # Official Person 1 M1 Report & Table
├── README.md                  # Team overview & developer documentation (this file)
└── allcontext.md              # Complete context specification for AI assistants
```

---

## 2. Quick-Start Guide for Teammates (Persons 2, 3, & 4)

Whether you are implementing **Monte Carlo (Person 2)**, **SARSA / Q-Learning (Person 3)**, or **Deep Q-Networks / DQN (Person 4)**, the interface contract is identical.

### A. Importing the Environment
You can import directly from the modular package or from the root:
```python
from src.simulator import BlackjackEnv

# Alternatively (backward-compatible):
# from blackjack_env import BlackjackEnv
```

### B. Environment Modes
```python
# 1. Milestone 1 Default: Single-deck, fresh shuffle every hand (Standard M1 evaluation)
env = BlackjackEnv(num_decks=1, reshuffle_every_hand=True, infinite_deck=False, sab=True, seed=42)

# 2. Gymnasium Baseline Mode: Infinite deck with replacement (Matches gym.make('Blackjack-v1'))
env_gym = BlackjackEnv(infinite_deck=True, sab=True, seed=42)

# 3. Milestone 2 Mode: 6-Deck Persistent Shoe with Penetration (For Card Counting & DQN)
env_m2 = BlackjackEnv(num_decks=6, reshuffle_every_hand=False, penetration=0.25, sab=True)
```

### C. State / Observation Space
The state returned by `reset()` and `step()` is a 3-tuple of Python integers:
$$\text{state} = (\text{player\_total}, \text{dealer\_upcard}, \text{usable\_ace})$$

| Component | Type | Range | Description |
|---|---|---|---|
| `player_total` | `int` | `4` to `21` (up to `31` on bust) | Sum of player's hand with Aces counted optimally. |
| `dealer_upcard` | `int` | `1` to `10` | Face card of dealer (`1` = Ace, `2-9` = number cards, `10` = 10/J/Q/K). |
| `usable_ace` | `int` | `0` or `1` | `1` if player holds an Ace currently valued as 11 without busting; `0` otherwise. |

> **Important for Tabular RL (Persons 2 & 3)**:
> All three state components are plain Python `int`s. You can directly index NumPy Q-tables without type casting:
> ```python
> q_table = np.zeros((22, 11, 2, 2))  # (player_total, dealer_upcard, usable_ace, action)
> q_value = q_table[player_total, dealer_upcard, usable_ace, action]
> ```

### D. Action Space
`Discrete(2)`:
- `0`: **STAND** (Stick) — End the player's turn; dealer reveals hole card and draws to S17.
- `1`: **HIT** — Draw one card from the shoe.

### E. Reward Function
- **Win**: `+1.0` (Player total > dealer total, or dealer busts, or player natural beats non-natural).
- **Loss / Bust**: `-1.0` (Player busts, or dealer total > player total).
- **Push / Tie**: `0.0` (Player total == dealer total, or both have naturals).

### F. Standard RL Episode Loop
```python
from src.simulator import BlackjackEnv

env = BlackjackEnv(num_decks=1, reshuffle_every_hand=True, seed=42)

obs, info = env.reset(seed=42)
player_total, dealer_upcard, usable_ace = obs

done = False
while not done:
    # Example: Select action from Q-table or policy
    action = 1 if player_total < 17 else 0  # 0 = STAND, 1 = HIT
    
    obs, reward, terminated, truncated, info = env.step(action)
    player_total, dealer_upcard, usable_ace = obs
    done = terminated or truncated

# Terminal info dictionary contains:
# info["player_hand"]  -> list[int]
# info["dealer_hand"]  -> list[int]
# info["dealer_total"] -> int
# info["outcome"]      -> "win" | "loss" | "push"
print(f"Hand result: {info['outcome']} (Reward: {reward})")
```

---

## 3. Simulator Rules & Casino Edge-Case Details

1. **Dealer Stands on Soft 17 (S17)**:
   - Dealer draws cards while total is $< 17$.
   - If dealer reaches 17 with an Ace counted as 11 (e.g., $A + 6 = 17$), dealer **STANDS** (casino S17 standard, matching Gymnasium).
   - If dealer has soft 18–21, dealer stands. If dealer exceeds 21 with Ace as 11, Ace converts to 1 and dealer continues drawing if total $< 17$.
2. **Sutton & Barto (SAB) Natural Rule (`sab=True`)**:
   - A player natural 21 (Ace + 10-value card on the deal) automatically wins (`+1.0`) against a dealer 21 made with 3 or more cards.
   - If both player and dealer have a natural, it is a push (`0.0`).
3. **Player Bust Short-Circuit**:
   - If player hits and total $> 21$, the episode terminates immediately with reward `-1.0`. The dealer does **not** draw cards.
4. **Dynamic Usable Ace Conversion**:
   - Aces are dynamically evaluated as 11 if `total + 10 <= 21`, otherwise 1. When a player with a soft hand (e.g., $A + 3 = 14$, `usable_ace=1`) hits a high card (e.g., 9), the Ace automatically converts to 1 ($1 + 3 + 9 = 13$, `usable_ace=0`) avoiding a premature bust.

---

## 4. Running Tests and Validation

### Run Unit Tests (`pytest`)
To run the full 49-test suite covering deck physics, hand rules, soft 17, and Gymnasium parity:
```bash
# Run modular test suite:
pytest src/tests -v

# Or use the root test runner:
python -m src.test_blackjack
```

### Run Multi-Seed Statistical Validation
To replicate the 5-seed $\times$ 100,000 hands ($N = 3,000,000$ hands total) benchmark:
```bash
# Run validation script:
python -m src.validate_simulator
```
This script computes 95% confidence intervals across all seeds and updates the report in `test_results/milestone1_person1_deliverables.md`.

---

## 5. Statistical Validation Results (Person 1 Deliverable)

Comparison across **5 independent random seeds** (`[42, 101, 2026, 777, 999]`) $\times$ **100,000 hands/seed** = **500,000 hands** per environment-policy pair ($z = 1.96$ for 95% CIs):

### Policy: Dealer-Mimic (`HIT < 17`, `STAND >= 17`)
| Environment | Avg Reward ($\pm$95% CI) | Win Rate (%) | Loss Rate (%) | Push Rate (%) | Bust Rate (%) | Usable Ace (%) |
|---|---|---|---|---|---|---|
| **Gymnasium Blackjack-v1** | $-0.0773 \pm 0.0043$ | $41.05 \pm 0.22$ | $48.78 \pm 0.22$ | $10.17 \pm 0.10$ | $28.24 \pm 0.05$ | $14.86 \pm 0.14$ |
| **Custom (Infinite Deck)** | $-0.0778 \pm 0.0024$ | $41.05 \pm 0.13$ | $48.83 \pm 0.13$ | $10.11 \pm 0.09$ | $28.28 \pm 0.07$ | $14.75 \pm 0.15$ |
| **Custom (1-Deck Reshuffle)** | $-0.0777 \pm 0.0011$ | $41.19 \pm 0.05$ | $48.96 \pm 0.11$ | $9.85 \pm 0.14$ | $28.36 \pm 0.12$ | $14.98 \pm 0.07$ |

### Policy: Random (50/50 Uniform Action Selection)
| Environment | Avg Reward ($\pm$95% CI) | Win Rate (%) | Loss Rate (%) | Push Rate (%) | Bust Rate (%) | Usable Ace (%) |
|---|---|---|---|---|---|---|
| **Gymnasium Blackjack-v1** | $-0.3946 \pm 0.0011$ | $28.21 \pm 0.04$ | $67.67 \pm 0.07$ | $4.12 \pm 0.04$ | $31.27 \pm 0.13$ | $14.81 \pm 0.13$ |
| **Custom (Infinite Deck)** | $-0.3961 \pm 0.0014$ | $28.13 \pm 0.08$ | $67.74 \pm 0.09$ | $4.13 \pm 0.08$ | $31.26 \pm 0.15$ | $14.86 \pm 0.07$ |
| **Custom (1-Deck Reshuffle)** | $-0.3900 \pm 0.0018$ | $28.51 \pm 0.11$ | $67.51 \pm 0.09$ | $3.97 \pm 0.06$ | $31.30 \pm 0.15$ | $14.98 \pm 0.07$ |

> **Key Finding**: The difference between Gymnasium and Custom Infinite Deck under Dealer-Mimic policy is only **0.00054**, well within 95% confidence intervals, proving **complete empirical and statistical equivalence**.

---

## 6. Project Roadmap & Milestone 2 Preview

- **Milestone 1 (Current)**: Validated simulator delivered, API contract standardized, baseline policies benchmarked.
- **Milestone 2**:
  - Persons 2 & 3 implement Tabular MC, SARSA, and Q-Learning on basic strategy.
  - Scale environment to **6-Deck Persistent Shoe** with Hi-Lo Card Counting (running count, true count, penetration ratio).
  - Person 4 implements **Deep Q-Networks (DQN)** with count-augmented states and variable bet sizing ($1\times$ to $5\times$), demonstrating where tabular RL fails due to state-space explosion ($> 10^5$ states) and DQN succeeds.

---

*Author: Yug Patel (Simulator & Environment Lead) — CMPT 310 RL Group Project*

---

## Part 2: Baselines and Monte Carlo control

All Python code lives under `src/`, with tests in `src/tests/`. The legacy basic-strategy heuristic differs from Part 2's
hit/stand strategy; use `src/baseline_policies.py` for Part 2 experiments.

```text
src/baseline_policies.py    Random, S17 dealer-mimic, and basic strategy
src/monte_carlo.py          First-visit MC control and Q-table save/load
src/train.py                Training and preliminary outcome counts
src/tests/test_baselines.py      Baseline tests and independent strategy check
src/tests/test_monte_carlo.py    MC, persistence, CLI, and simulator integration tests
requirements.txt       Gymnasium, NumPy, and pytest
results/
    monte_carlo.npz
    training_config.json
    training_history.csv
    preliminary_results.json
```

Install and run from the repository root (tested with Python 3.12):

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.train --episodes 100000 --epsilon 0.1 --gamma 1.0 --seed 42 \
  --eval-episodes 10000 --eval-seed 2026 --output-dir results
python -m pytest -q
python -m src.train --evaluate-only results/monte_carlo.npz \
  --eval-episodes 10000 --eval-seed 2026 --output-dir /tmp/blackjack-recheck
```

On Windows activate with `.venv\Scripts\Activate.ps1`.
For Part 2 tests only, run `python -m pytest src/tests/test_baselines.py src/tests/test_monte_carlo.py -q`.
Output files are replaced on each run; use `--output-dir` to keep experiments
separate. CLI defaults remain 500,000 training and 50,000 evaluation episodes;
the explicit command above reproduces the retained 100,000-episode run.

Rules and policies:

- Gymnasium `Blackjack-v1`, S17 dealer, infinite draws with replacement, no
  splitting, doubling, surrender, or card counting. There is no reshuffle cycle.
- State is `(player_total, dealer_upcard, usable_ace)`. Ace upcard is 1;
  a usable ace counts as 11 until it would bust, then as 1. Actions are
  `0 = stand`, `1 = hit`.
- Defaults are `natural=False, sab=False`: wins +1, losses -1, ties 0;
  naturals have no payout bonus or priority over another 21. `--sab` enables
  the player-natural priority rule, still paying +1. Natural status is not
  separately encoded in the three-value state.
- Random chooses either action uniformly. Dealer-mimic hits below 17 and
  stands on hard/soft 17+. Basic strategy hits hard <=11; hard 12 stands
  against 4–6; hard 13–16 stand against 2–6; hard 17+ stand. Soft <=17 hit;
  soft 18 stands against 2–8; soft 19+ stand. Other cases hit.
- Basic strategy is verified against independent expected returns for the
  default infinite-deck S17 hit/stand model. It does not model finite-shoe
  composition or unavailable casino actions.

MC starts Q and counts at zero, using arrays indexed by
`(player_total, dealer_upcard, usable_ace, action)` with shape `(32, 11, 2, 2)`.
For each complete episode it computes `G_t = R_(t+1) + gamma * G_(t+1)`
backward, then scans forward to update only each pair's first visit:
`N(s,a) += 1; Q(s,a) += (G_t - Q(s,a)) / N(s,a)`.
With fixed epsilon, actions are uniform with probability epsilon and greedy
otherwise; exact Q ties choose stand. Nonterminal truncation raises an error.

`monte_carlo.npz` stores Q, visit counts, and JSON metadata without pickles;
`training_config.json` makes settings, rules, versions, and timing readable.
`training_history.csv` keeps block means with exploration enabled, not per-hand
history. `preliminary_results.json` records counts, rates, reward, and evaluation
settings. Evaluation uses fresh environments and greedy MC without updates.
Environment and policy RNGs are seeded separately; only the first reset is
seeded. Equal starting seeds do not guarantee paired hands across policies.
Fixed epsilon is not a GLIE schedule; single-seed results are preliminary and
make no claim of convergence or statistical superiority.

To use the custom simulator without changing the algorithm:

```python
from src.simulator import BlackjackEnv
from src.monte_carlo import MonteCarloAgent, TrainingConfig, train

env = BlackjackEnv(infinite_deck=True, sab=False, natural=False)
try:
    agent, history = train(env, TrainingConfig(episodes=100000, seed=42))
finally:
    env.close()
agent, metadata = MonteCarloAgent.load("results/monte_carlo.npz")
action = agent.greedy_policy((16, 10, 0))
```

The required environment interface is `reset(seed=...) -> (state, info)` and
`step(action) -> (state, reward, terminated, truncated, info)`. For CLI integration,
replace `make_environment()` and update its saved environment metadata together.
The custom default uses a finite deck and SAB rules, so align rules explicitly
and retrain when they change. Persistent shoes omit deck history from this state.
