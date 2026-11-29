# Milestone 2 Team Interface Agreement
**CMPT 310 Reinforcement Learning Group Project**  
**Document Owner**: Person 1 (Simulator & Environment Lead)  
**Status**: Adopted & Implemented in `src/simulator/`

---

## 1. Overview & Purpose
This document establishes the official interface contract for **Milestone 2**. All team members (Monte Carlo, Q-Learning, DQN) must import and interact with the simulator through the shared `make_environment(...)` factory and adhere to the standardized observation, action, betting, and scoring definitions described here.

---

## 2. Moves & Legal Actions
The action space is `Discrete(3)`:
- `0` = **STAND**: Player stops drawing. Dealer plays out hand to S17.
- `1` = **HIT**: Player draws one card. May continue hitting until standing or busting ($>21$).
- `2` = **DOUBLE**: Allowed **only on the opening 2-card hand**. Player doubles active bet, draws exactly one card, and the hand immediately ends (dealer plays out hand unless player busted).

### Legal Move Masking
Because `DOUBLE` (action 2) is only legal on the initial 2-card deal, the environment returns the list and binary mask of legal actions on every step in `info`:
- **Opening hand (2 cards)**:
  - `info["legal_actions"] = [0, 1, 2]`
  - `info["action_mask"] = [1, 1, 1]`
- **Subsequent steps (3+ cards)**:
  - `info["legal_actions"] = [0, 1]`
  - `info["action_mask"] = [1, 1, 0]`

#### Note for Q-Learning & DQN Updates:
When computing the target value $r + \gamma \max_{a' \in \text{legal}} Q(s', a')$, you **must mask out illegal actions** in the next state:
```python
# In Q-learning / DQN update:
legal_next = info["legal_actions"]  # or use info["action_mask"]
max_q_next = max(Q[next_state][a] for a in legal_next)
```
Attempting an illegal action raises a descriptive `ValueError`.

---

## 3. Betting Step Mechanics
In real casino Blackjack, the player must place their bet **before** seeing any cards. They only know the current state of the shoe (the count), not their hand.

The environment supports two operational modes:

### Mode A: Standard Play Mode (`enable_bet_step=False`, Default)
- Suitable for fixed 1-unit betting (Milestone 1 parity and basic strategy training).
- Hand is dealt immediately on `reset()`. Active bet is $1.0$ unit (or $2.0$ units if `DOUBLE` is played).

### Mode B: Pre-Deal Betting Phase (`enable_bet_step=True`)
- Hand execution follows a two-phase protocol:
  1. **Phase 1 (`phase = "bet"`)**:
     - `obs, info = env.reset()`
     - Observation returns $(0, 0, 0, \text{count\_feature})$. Cards are **not** dealt yet.
     - `info["phase"] = "bet"`, `info["legal_actions"] = [1, 2, 3, 4, 5]` (allowed bet sizes).
  2. **The Bet Step**:
     - The agent chooses a bet based purely on count information: `obs, reward, done, _, info = env.step(bet_amount)`
     - Cards are dealt from the persistent shoe. Reward is `0.0`, `done = False`.
     - `info["phase"] = "play"`, `info["legal_actions"] = [0, 1, 2]`.
  3. **Phase 2 (`phase = "play"`)**:
     - Agent selects actions from `[0, 1, 2]`.
     - Terminal reward equals $\text{outcome} \times \text{bet}$ (or $\pm 2 \times \text{bet}$ if `DOUBLE`).

---

## 4. Card Information (3 Levels)
Configured via the `card_info` argument in `make_environment(card_info=...)`:

| Level | Argument | Observation Format | Description |
|---|---|---|---|
| **Level 0 (None)** | `"none"` | `(player_total, dealer_upcard, usable_ace)` (3-tuple of `int`) | Baseline M1 state; no card count. |
| **Level 1 (Hi-Lo)** | `"hilo"` | `(player_total, dealer_upcard, usable_ace, true_count_bin)` (4-tuple of `int`) | True count rounded and clamped to 13 discrete bins: $\{-6, -5, \dots, 0, \dots, +5, +6\}$. |
| **Level 2 (Exact)** | `"exact"` | `(player_total, dealer_upcard, usable_ace, remaining_cards_tuple)` (3 `int`s + 10-tuple) | Exact inventory of cards left for each rank $[1, 2, \dots, 10]$ (where 10 includes 10, J, Q, K). |

### Hi-Lo Card Values
- Low cards (`2, 3, 4, 5, 6`): $+1$
- Neutral cards (`7, 8, 9`): $0$
- High cards (`10, J, Q, K, A`): $-1$

$$\text{Running Count} = \sum_{\text{visible cards}} \text{HiLo}(c)$$
$$\text{True Count} = \frac{\text{Running Count}}{\max\left(0.5, \frac{\text{Cards Unseen}}{52}\right)}$$
$$\text{true\_count\_bin} = \text{clamp}(\text{round}(\text{True Count}), -6, +6)$$

> **CRITICAL RULE: Dealer Hole Card Hidden Until Turned Over**:  
> In accordance with official casino Blackjack rules, the dealer's face-down card (the hole card) is **hidden**. The simulator **does not** count the hole card when cards are dealt. The count only includes visible cards: the player's cards and the dealer's face-up card. The hole card is only turned over and added to the running count when the dealer begins their turn (or when the round terminates on player bust). Similarly, in `"exact"` mode, the hole card's rank is not deducted from the unrevealed inventory until revealed.

*(Note: Raw continuous `running_count`, `true_count`, and `penetration` are always available in the `info` dictionary across all modes).*

---

## 5. Shared Environment Factory: `make_environment(...)`
To prevent accidental rule divergences, **everyone must instantiate environments through this function**:

```python
from src.simulator import make_environment

# Example: 6-Deck persistent shoe with Hi-Lo count (Milestone 2 Standard)
env = make_environment(
    num_decks=6,
    reshuffle_every_hand=False,  # persistent shoe
    penetration=0.25,            # reshuffle when <= 25% remains (75% dealt)
    sab=True,                    # Sutton & Barto natural rule
    card_info="hilo",            # "none", "hilo", or "exact"
    allow_double=True,           # allows DOUBLE action (2)
    enable_bet_step=False,       # Set True for variable bet sizing
    seed=42,
)
```

---

## 6. Scoring, Evaluation & Statistical Standards
To ensure confidence intervals mean the exact same thing across all team reports:
- **Scoring Unit**: All returns are evaluated in **bet units** (e.g., $+1.0$ for standard win, $+2.0$ for double win).
- **Seeds**: Exactly **5 independent random seeds**: `[42, 101, 2026, 777, 999]`.
- **Evaluation Budget**: **100,000 hands per seed** (500,000 hands total per condition).
- **Confidence Intervals**: 95% Confidence Intervals calculated across the 5 seed averages using $z = 1.96$:
  $$\text{CI}_{95\%} = \pm 1.96 \times \frac{\text{std\_dev}}{\sqrt{5}}$$
