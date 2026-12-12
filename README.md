# Learning to Play Blackjack: CMPT 310 Group 8

Can a reinforcement-learning agent teach itself to play blackjack, and does knowing which cards have been played (card counting) help it win?

We built our own blackjack simulator and trained three kinds of agents in it: **Monte Carlo control**, **Q-learning** and a **Deep Q-Network (DQN)**. Each agent was tested with three levels of card information (none, the Hi-Lo count, and the exact cards left in the shoe) and, for some agents, with the option to change its bet based on the count.

**Team:** Yug Patel (simulator and validation) · Dhara Patel (Monte Carlo and baselines) · Brandan Kwok (Q-learning) · Kylie Seto (DQN)

CMPT 310 – D200 Introduction to Artificial Intelligence, Simon Fraser University, Fall 2026.

---

## Contents

1. [Setup](#setup)
2. [Quick check](#quick-check)
3. [Project structure](#project-structure)
4. [The simulator](#the-simulator)
5. [Running each part](#running-each-part)
6. [Results](#results)
7. [Test suite and simulator validation](#test-suite-and-simulator-validation)
8. [Limitations](#limitations)
9. [References](#references)

---

## Setup

Tested with **Python 3.12**. Run every command from the repository root.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows cmd: .venv\Scripts\activate
                                   # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Dependencies (`requirements.txt`): NumPy, PyTorch (CPU is enough), Gymnasium, Matplotlib and pytest.

Always run scripts as modules (`python -m src.<folder>.<file>`), not by file path, so Python can find the `src` package.

---

## Quick check

These commands confirm everything runs. The training runs use small numbers of hands and write to a scratch folder, so they don't overwrite the saved results.

```bash
python -m pytest -q
python -m src.monte_carlo.train_monte_carlo_m1 --episodes 50000 --eval-episodes 10000 --output-dir results/_check/mc_m1
python -m src.q_learning.train_q_learning_m2 --episodes 50000 --log-every 10000 --eval-episodes 10000 --output-dir results/_check/q_m2
python -m src.dqn.train_dqn_m2 --models dqn_none_fixed_bet --skip-q --episodes 20000 --eval-episodes 5000 --train-seeds 42 --eval-seeds 2026 --output-dir results/_check/dqn
```

Delete `results/_check/` afterwards. Scores from these short runs are worse than the saved results; they only show that the code works.

---

## Project structure

```
src/
  simulator/         Blackjack environment: cards, shoe, rules, Gymnasium-style env, shared factory
  baseline_policies.py   Random, dealer mimic and basic strategy (with doubling)
  baseline_table.py      Builds the baseline results table from saved results
  monte_carlo/       First-visit Monte Carlo control, Milestone 1 and 2, experiment runner, plots
  q_learning/        Q-learning, Milestone 1 and 2, Hi-Lo, bet sizing, plots and analysis
  dqn/               PyTorch Deep Q-Network, training, agent comparison plots
  validation/        Compares our simulator with Gymnasium's Blackjack-v1
  tests/             pytest suite for the simulator and every agent
results/
  monte_carlo_m1/    Milestone 1 Monte Carlo run and figures
  q_learning_m1/     Milestone 1 Q-learning run and figures
  monte_carlo_m2/    Shared five-seed Milestone 2 experiments (all agents and baselines)
  q_learning_m2/     Q-learning Milestone 2: no count (seed 42 + seed1-3), Hi-Lo, bet sizing, figures
  dqn_m2/            DQN results, tuning runs, three-agent comparison figures
  dqn_hilo_learned_bet/  DQN trained to choose its bet from the Hi-Lo count
  baselines/         Baseline results table (random, dealer mimic, basic strategy)
  validation/        Simulator check against Gymnasium Blackjack-v1
```

---

## The simulator

Written in `src/simulator/`. The rules match casino blackjack with a few simplifications:

- Six decks, reshuffled once 75% of the cards are dealt (Milestone 1 used one deck, reshuffled every hand).
- Dealer stands on all 17s.
- Moves: **STAND (0)**, **HIT (1)** and **DOUBLE (2)**. DOUBLE is only allowed on the first two cards; always check `info["legal_actions"]`. No splitting or surrender.
- Rewards follow Sutton and Barto (`sab=True`): +1 for a win, −1 for a loss, 0 for a tie, doubled after DOUBLE. By default a natural blackjack pays 1-to-1 and beats a non-natural 21. With `natural=True` (the `--natural` option on the training scripts) a natural pays 3-to-2 (+1.5 × bet), as in a casino; two naturals still tie.
- Card information (`card_info`): `"none"` gives `(player total, dealer up-card, usable ace)`; `"hilo"` adds the Hi-Lo true count, binned from −6 to +6; `"exact"` adds the number of cards left of each of the 10 ranks. The dealer's face-down card is only counted once it is turned over.
- Optional betting step (`enable_bet_step=True`): before the deal, the agent sees only the count and bets 1 to 5 units.

All Milestone 2 code uses the shared factory, so every agent plays by the same rules:

```python
from src.simulator import make_environment

env = make_environment(card_info="hilo", seed=42)   # 6 decks, DOUBLE allowed
obs, info = env.reset()
done = False
while not done:
    action = 1 if obs[0] < 17 else 0                # hit below 17, otherwise stand
    obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated
```

Pass `seed` when creating the environment: the shoe is shuffled as soon as it is built.

---

## Running each part

Full runs take minutes to hours. The defaults reproduce the saved results.

### Milestone 1 (one deck, hit or stand only)

```bash
python -m src.monte_carlo.train_monte_carlo_m1      # writes results/monte_carlo_m1/
python -m src.monte_carlo.plot_monte_carlo_m1
python -m src.q_learning.train_q_learning_m1        # writes results/q_learning_m1/
python -m src.q_learning.plot_q_learning_m1
```

Both train for 1,000,000 hands (seed 42) and test on 200,000 hands (test seed 2026) against random, dealer mimic and basic strategy.

### Milestone 2: Monte Carlo

First-visit Monte Carlo control (`src/monte_carlo/monte_carlo_m2.py`). It plays each hand to the end, then updates the average result of every move it made, with 10% random moves while training.

```bash
python -m src.monte_carlo.run_experiments_m2 --agents monte_carlo --card-info none hilo
```

Trains for 1,000,000 hands per seed on 5 seeds (42, 101, 2026, 777, 999) and tests on 100,000 hands per seed. The Hi-Lo agent is tested twice: with a flat bet, and with a fixed bet ramp (bet the count, between 1 and 5 units). Results are saved in `results/monte_carlo_m2/` (`summary.csv` holds the averages).

Figures:

```bash
python -m src.monte_carlo.plot_monte_carlo_m2
```

Reads the saved results in `results/monte_carlo_m2/` and saves two figures to `results/monte_carlo_m2/figures/`:

- `fixed_bet_returns.png`: average reward per hand for each agent and card-information level.
- `deviations_by_count.png`: how often Monte Carlo's moves differ from basic strategy at each Hi-Lo count.

Use `--results-dir` to plot results saved in another folder.

`run_experiments_m2.py` is the team's shared experiment script, not only a Monte Carlo script: it can train and test every player (the three baselines, Monte Carlo, Q-learning and the DQN) with the same rules, seeds and test hands. `--agents` chooses which players it runs; with no `--agents` it runs all of them. Other useful options: `--seeds`, `--train-hands`, `--eval-hands`, `--jobs` (parallel runs), `--resume` and `--output-dir`.

### Milestone 2: Q-learning

```bash
# No count: seed 42, then seeds 1-3
python -m src.q_learning.train_q_learning_m2 --output-dir results/q_learning_m2
python -m src.q_learning.train_q_learning_m2 --seed 1 --output-dir results/q_learning_m2/seed1

# Hi-Lo count (default output: results/q_learning_m2/q_learning_m2_hilo)
python -m src.q_learning.train_q_learning_m2 --card-info hilo
python -m src.q_learning.train_q_learning_m2 --card-info hilo --seed 1 --output-dir results/q_learning_m2/q_learning_m2_hilo/seed1

# Bet sizing: learns a bet (1-5) for each count
python -m src.q_learning.q_learning_m2_bet

# Average result at each Hi-Lo count for a trained agent
python -m src.q_learning.result_by_count results/q_learning_m2/q_learning_m2.npz
```

Defaults: 3,000,000 training hands, learning rate 0.005, 10% exploration, tested on 200,000 hands (test seed 2026). Repeat the seed commands for seeds 2 and 3.

Figures:

```bash
python -m src.q_learning.plot_q_learning_m2 --run-dirs results/q_learning_m2 results/q_learning_m2/seed1 results/q_learning_m2/seed2 results/q_learning_m2/seed3
python -m src.q_learning.compare_info_levels        # no count vs Hi-Lo learning curves
python -m src.q_learning.plot_hilo_maps             # Hi-Lo strategy maps at counts -3, 0 and +3
```

Pass all four `--run-dirs` to `plot_q_learning_m2`; without them it plots seed 42 only.

### Milestone 2: DQN

A Deep Q-Network built in PyTorch (`src/dqn/dqn_m2.py`): a neural network with two hidden layers of 64 units. It trains from a replay buffer of past moves, with a separate target network, and only ever picks legal moves. It accepts all three card-information levels.

```bash
python -m src.monte_carlo.run_experiments_m2 --agents dqn --card-info none hilo exact --dqn-train-hands 300000
```

Trains for 300,000 hands per seed on the same 5 seeds and tests on 100,000 hands per seed, using the shared experiment script. Results are saved in `results/monte_carlo_m2/` alongside the Monte Carlo results.

Figures:

```bash
python -m src.dqn.plot_agent_comparison_m2
```

Reads the saved five-seed results in `results/monte_carlo_m2/` and saves five figures to `results/dqn_m2/figures/`:

- `agent_return_comparison_m2.png`: average reward per hand for the DQN, Q-learning and Monte Carlo at each card-information level.
- `outcome_rates_m2.png`: win, loss and tie rates for each agent.
- `learning_curves_m2.png`: average training reward and how often each agent doubles, as training goes on.
- `policy_map_none_m2.png` and `policy_map_hilo_tc_0_m2.png`: the move each agent picks for every player total and dealer card (no count, and Hi-Lo at count 0).

The comparison figures also include a Q-learning Hi-Lo run with only 100,000 training hands, stored in `results/dqn_m2/comparison_data/`, so that point is lower than the 3,000,000-hand Q-learning results above.

### Baseline table

```bash
python -m src.baseline_table
```

Builds the table of random, dealer mimic and basic strategy results from the saved Milestone 1 and Milestone 2 results (no training) and saves it to `results/baselines/baseline_table.csv` and `baseline_table.md`.

### 3:2 blackjack payout

By default a natural blackjack pays 1-to-1. Every Milestone 2 script also takes `--natural`, which pays 3-to-2 as in a casino. The Monte Carlo, DQN and baseline commands below all use the shared `run_experiments_m2.py` script; only the `--agents` list changes. These runs are saved in separate `_natural` folders, so the 1:1 results above are not touched.

**Monte Carlo:** no count and Hi-Lo, flat bet and bet ramp, 5 seeds:

```bash
python -m src.monte_carlo.run_experiments_m2 --natural --agents monte_carlo --card-info none hilo --output-dir results/monte_carlo_m2_natural
python -m src.monte_carlo.plot_monte_carlo_m2 --results-dir results/monte_carlo_m2_natural
```

**Q-learning:** same settings and seeds as the 1:1 runs (3,000,000 training hands; seeds 42, 1, 2 and 3; 200,000 test hands), plus bet sizing and results at each count:

```bash
python -m src.q_learning.train_q_learning_m2 --natural                    # results/q_learning_m2_natural/none
python -m src.q_learning.train_q_learning_m2 --natural --seed 1 --output-dir results/q_learning_m2_natural/none/seed1
python -m src.q_learning.train_q_learning_m2 --natural --card-info hilo   # results/q_learning_m2_natural/hilo
python -m src.q_learning.train_q_learning_m2 --natural --card-info hilo --seed 1 --output-dir results/q_learning_m2_natural/hilo/seed1
python -m src.q_learning.q_learning_m2_bet --natural                      # results/q_learning_m2_natural/bet
python -m src.q_learning.result_by_count results/q_learning_m2_natural/none/q_learning_m2.npz --natural
```

Figures are saved to `results/q_learning_m2_natural/figures/` and `results/q_learning_m2_natural/hilo/figures/`:

**DQN:** no count, Hi-Lo and exact cards with a fixed bet, plus the versions that learn their bet, 5 seeds:

```bash
python -m src.monte_carlo.run_experiments_m2 --natural --agents dqn --card-info none hilo exact --dqn-train-hands 300000 --learned-dqn-bets --output-dir results/dqn_m2_natural
```

For fixed-bet versus learned-bet comparison figures from a Hi-Lo DQN run:

```bash
python -m src.dqn.plot_betting_comparison_m2 --results-dir results/dqn_m2_hilo_natural_1m
```

This saves `compare_betting_modes.png`, `learning_curve_m2.png`, `policy_map_m2.png`, and `results_comparison_m2.png` under that run's `figures/` folder. The comparison is fixed versus learned betting; a no-count versus Hi-Lo comparison requires results for both information levels.

**Baselines:** random, dealer mimic and basic strategy (no training, so this is quick), then the baseline table with an extra 3:2 section:

```bash
python -m src.monte_carlo.run_experiments_m2 --natural --agents random dealer_mimic basic_strategy --card-info none --output-dir results/baselines_m2_natural
python -m src.baseline_table --natural-summary results/baselines_m2_natural/summary.csv
```

The Monte Carlo and DQN runs are long. Add `--jobs 4` to run four games at once, and `--resume` to continue after an interruption without repeating finished runs. Keep each run in its own output folder, as above: every run of `run_experiments_m2` rewrites its folder's `summary.csv` with only the agents in that run.

---

## Results

Average reward per hand on new test hands (−0.035 means losing 3.5 cents per $1 bet). No agent made a profit: the house edge is built into the game.

**Milestone 1** (one deck, hit or stand, 1,000,000 training hands, 200,000 test hands):

| Player | Reward per hand | Matches basic strategy |
| --- | --- | --- |
| Basic strategy | −0.0404 | — |
| Monte Carlo | −0.0410 | 97.1% of situations |
| Q-learning | −0.0463 | 95.4% of situations |

**Baselines** (from `python -m src.baseline_table`; full table with win, loss, tie and double rates in `results/baselines/baseline_table.md`):

| Baseline | Milestone 1 (1 deck, hit or stand; 1 run × 200,000 hands) | Milestone 2 (6 decks, DOUBLE; 5 seeds × 100,000 hands) |
| --- | --- | --- |
| Random | −0.3902 ± 0.0039 | −0.5087 ± 0.0033 |
| Dealer mimic | −0.0771 ± 0.0041 | −0.0764 ± 0.0034 |
| Basic strategy | −0.0404 ± 0.0042 | −0.0315 ± 0.0041 |

In Milestone 2, random play also doubles about a third of the time, which is why it loses more.

**Milestone 2** (six decks, DOUBLE allowed):

| Agent | Training | No count | Hi-Lo count | Hi-Lo with bet sizing | Exact cards |
| --- | --- | --- | --- | --- | --- |
| Monte Carlo | 1M hands, 5 seeds | −0.0349 | −0.0478 | −0.0621 (bet ramp) | — |
| Q-learning | 3M hands, 4 seeds | −0.0359 | −0.0498 | −0.0503 (always bets 1) | — |
| DQN | 300k hands, 5 seeds | −0.0678 | −0.0656 | — | −0.0766 |

Each agent was trained and tested with its own settings, so the fairest comparison is within each row.

What we found:

- **The agents learned good strategies.** Monte Carlo without the count came closest to basic strategy.
- **Card information gave little or no benefit.** The count made the tabular agents worse, mainly because it multiplies the number of situations to learn by 13. It helped the DQN by only 0.002.
- **The count is real but not enough.** A trained agent loses about 0.064 per hand at count −6 and about 0.026 at counts +1 to +3, and the agents change their play at high counts. Q-learning doubles in 36 situations at count +3 against 14 at count 0, and Monte Carlo moves differ from basic strategy in 17.6% of decisions at high counts against 7.8% at count 0. But no count was ever profitable, so betting more never paid off.

---

## Test suite and simulator validation

```bash
python -m pytest -q                       # full test suite
python -m src.validation.validator        # simulator vs Gymnasium Blackjack-v1 (about 3 minutes)
```

The validator plays 5 seeds × 100,000 hands with random and dealer-mimic play in Gymnasium's `Blackjack-v1` and in our simulator (infinite deck and one deck), prints a comparison table, and saves it to `results/validation/gymnasium_check.csv` and `gymnasium_check.md`. With an infinite deck, our simulator matches Gymnasium within about 0.0005 reward per hand. Use `--hands-per-seed` for a quicker, rougher check.

---

## Limitations

- **Harder game than a real casino:** the reported results pay 1-to-1 for a blackjack instead of 3-to-2, and there is no splitting or surrender. These make the house edge larger, which is part of why counting never became profitable. The `--natural` option reruns any experiment with a 3-to-2 payout.
- **Unequal training:** each agent was trained with its own settings. The DQN had the fewest training hands (300,000, against 1,000,000 for Monte Carlo and 3,000,000 for Q-learning), which explains part of its gap.

---

## References

- R. S. Sutton and A. G. Barto, *Reinforcement Learning: An Introduction*, 2nd ed., MIT Press, 2018.
- Farama Foundation, Gymnasium `Blackjack-v1` environment.

