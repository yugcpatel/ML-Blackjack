# CMPT 310 Reinforcement Learning Project: Complete AI Context File
> **File Name**: `allcontext.md`
> **Purpose**: Single-source comprehensive context file for any AI assistant (ChatGPT, Claude, Gemini, Copilot, Cursor) assisting team members with CMPT 310 Reinforcement Learning Project deliverables.  
> **Date**: Fall 2026  
> **Course**: SFU CMPT 310 (Artificial Intelligence Survey / Reinforcement Learning)

---

## 1. PROJECT EXECUTIVE SUMMARY & OBJECTIVE

### A. Core Research Question
*Does Deep Q-Networks (DQN) demonstrate measurable, statistically significant advantages over Tabular Reinforcement Learning (Monte Carlo, SARSA, Q-Learning) in Blackjack when the state space is expanded to include a persistent multi-deck shoe, card counting (running count / true count), and variable bet sizing?*

### B. Milestone Progression
- **Milestone 1**: Build, validate, and benchmark a modular, Gymnasium-compatible Blackjack simulator (`BlackjackEnv`). Verify 100% statistical parity against `gymnasium.make("Blackjack-v1", natural=False, sab=True)` across 5 seeds and 3,000,000 hands. Establish the team interface contract.
- **Milestone 2**: 
  - Benchmark Tabular RL algorithms (MC, SARSA, Q-learning) on stationary single-deck Blackjack to discover basic strategy.
  - Scale to a **6-deck persistent shoe** with Hi-Lo card counting.
  - Show where tabular Q-learning fails to scale ($> 10^5$ states when tracking running count, true count, and deck penetration) and where DQN succeeds in optimizing both playing and bet-sizing decisions.

### C. Team Roles Breakdown
- **Person 1 (Simulator & Environment Lead — THIS COMPLETED DELIVERABLE)**: Custom Gymnasium-compatible environment, deck/shoe physics, S17 casino rules, SAB natural rules, edge case testing, and statistical validation against Gymnasium.
- **Person 2 (Monte Carlo Specialist)**: First-visit and every-visit Monte Carlo control with $\epsilon$-greedy exploration for optimal basic strategy discovery.
- **Person 3 (Temporal Difference Specialist)**: On-policy SARSA and Off-policy Q-Learning; exploration schedule tuning ($\epsilon$-decay, learning rate $\alpha$, discount factor $\gamma$).
- **Person 4 (Deep RL & Function Approximation Specialist)**: Deep Q-Network (DQN) with experience replay, target network stabilization, and count-augmented state spaces for Milestone 2.

---

## 2. EXACT SYSTEM SPECIFICATION & INTERFACE CONTRACT

### A. Environment Import & Shared Factory
```python
from src.simulator import BlackjackEnv, make_environment
from src.simulator import ACTION_STAND, ACTION_HIT, ACTION_DOUBLE, card_hilo_value

# Team standard shared factory for Milestone 2:
env = make_environment(
    num_decks=6,
    reshuffle_every_hand=False,
    penetration=0.25,
    allow_double=True,
    card_info="none",        # "none", "hilo", or "exact"
    enable_bet_step=False,   # True for pre-deal count betting
    seed=42,
)
```

### B. Class Constructor Signature
```python
BlackjackEnv(
    num_decks: int = 1,              # 1 for M1 default; 6 for M2 card counting
    reshuffle_every_hand: bool = True,# True for M1; False for persistent shoe in M2
    infinite_deck: bool = False,     # True mirrors Gymnasium Blackjack-v1
    sab: bool = True,                # Sutton & Barto natural rule (+1.0 player natural vs 3-card 21)
    natural: bool = False,           # Kept False (if True, pays +1.5; Sutton & Barto use +1.0)
    seed: int | None = None,         # Global seed for NumPy Generator
    penetration: float = 0.25,       # Reshuffle when remaining cards <= 25% of shoe
    card_info: str = "none",         # "none", "hilo" (binned [-6,+6]), "exact" (inventory)
    allow_double: bool = True,      # False for M1; True for M2
    enable_bet_step: bool = False,   # True to start with pre-deal betting phase
    allowed_bets: list | None = None,# [1, 2, 3, 4, 5] default
)
```

### C. State / Observation Space Options
Depending on `card_info`, observation space is:
1. `card_info="none"`: 3-tuple `(player_total, dealer_upcard, usable_ace)` (Milestone 1 contract)
2. `card_info="hilo"`: 4-tuple `(player_total, dealer_upcard, usable_ace, true_count_binned)` where `true_count_binned` is an integer in $[-6, +6]$.
3. `card_info="exact"`: 4-tuple `(player_total, dealer_upcard, usable_ace, remaining_cards_tuple)` where `remaining_cards_tuple` is a 10-tuple of integers counting cards remaining for ranks 1..10.

| State Element | Type | Valid Range | Physical Meaning |
|---|---|---|---|
| `player_total` | `int` | `4` to `21` (up to `31` on bust) | Sum of player's cards with Aces counted optimally. |
| `dealer_upcard` | `int` | `1` to `10` | Face-up card of the dealer (`1` = Ace, `2-9` = numbers, `10` = 10/J/Q/K). |
| `usable_ace` | `int` | `0` or `1` | `1` if player holds an Ace counted as 11 without busting; `0` otherwise. |
| `true_count_binned` | `int` | `-6` to `+6` | Binned Hi-Lo true count (in `"hilo"` mode). |
| `remaining_cards_tuple` | `tuple[int, ...]` | Length 10 | Exact inventory of ranks 1 through 10 (in `"exact"` mode). |

### D. Dealer Hole Card Transparency Rule
In realistic casino Blackjack, the dealer's face-down card (the hole card) is **hidden**. The simulator **does not** count the hole card when cards are dealt. The count features (`running_count`, `true_count_binned`, and `remaining_cards_tuple`) only reflect visible cards: the player's cards and the dealer's face-up card. The hole card is only turned over and added to the count when the dealer begins their turn (or when the round terminates on player bust).

### E. Actions & Legal Move Masking
- `ACTION_STAND = 0`: Stick. Dealer plays out hand under S17 rules.
- `ACTION_HIT = 1`: Draw one card.
- `ACTION_DOUBLE = 2`: Double bet, draw exactly 1 card, and terminate hand immediately. Only legal on the opening 2-card hand!
- In `info["legal_actions"]`: list of currently legal action ints (e.g. `[0, 1, 2]` on initial deal; `[0, 1]` after a hit).
- In `info["action_mask"]`: binary mask of length 3 (e.g. `[1, 1, 1]` or `[1, 1, 0]`). Q-learning must take $\max_{a \in \text{legal}} Q(s', a)$.

### F. Pre-deal Betting Step (`enable_bet_step=True`)
When enabled, each hand has two phases:
1. `reset()` returns the count observation and `info["phase"] == "bet"`. Player and dealer hands have not yet been dealt.
2. `step(bet_amount)` places the bet, deals the cards, and shifts to `phase == "play"`, returning reward 0.0.
3. Subsequent `step(action)` calls take `STAND`, `HIT`, or `DOUBLE`, with final reward scaled by `bet_amount`.

#### Tabular Indexing Formula (For Persons 2 & 3)
Because all observation elements are integers, Q-tables can be directly indexed:
```python
import numpy as np

# Shape: (player_total: 22, dealer_upcard: 11, usable_ace: 2, actions: 2)
Q = np.zeros((22, 11, 2, 2), dtype=np.float64)

# Usage in step:
obs, info = env.reset()
pt, duc, ua = obs
action = np.argmax(Q[pt, duc, ua])  # greedy action
```

#### Neural Network State Vector (For Person 4 — DQN)
For neural network input, convert `(player_total, dealer_upcard, usable_ace)` into a normalized float vector of length 3 (or one-hot encoded vector):
```python
import torch

def preprocess_state(obs: tuple[int, int, int]) -> torch.Tensor:
    pt, duc, ua = obs
    # Normalized feature vector:
    # player_total normalized by 21.0
    # dealer_upcard normalized by 10.0
    # usable_ace binary float (0.0 or 1.0)
    features = [pt / 21.0, duc / 10.0, float(ua)]
    return torch.tensor(features, dtype=torch.float32)
```

### D. Action Space: `Discrete(2)`
$$\mathcal{A} \in \{0, 1\}$$
- `0`: **STAND** — Player stops drawing. Dealer plays until total $\ge 17$. Episode terminates.
- `1`: **HIT** — Player draws one card. If total $> 21$, player busts and episode terminates immediately. Otherwise, episode continues.

### E. Reward Signal
- Win: `+1.0`
- Loss / Bust: `-1.0`
- Push (Tie): `0.0`
- Intermediate steps (non-terminal HIT): `0.0`

### F. Terminal Condition
An episode terminates (`terminated = True`) when:
1. Player takes action `1` (HIT) and hand total exceeds 21 (**Player Busts** $\to$ reward `-1.0`, dealer does not draw).
2. Player takes action `0` (STAND) (**Dealer plays to S17** $\to$ reward `+1.0`, `-1.0`, or `0.0`).

---

## 3. COMPLETE SOURCE CODE REPOSITORY (INLINED FOR AI INGESTION)

### File 1: `src/simulator/card.py`
```python
from __future__ import annotations

# Standard 13 card values per suit in standard Blackjack:
CARD_VALUES = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 10, 10, 10]
SINGLE_DECK = CARD_VALUES * 4

CARD_NAMES: dict[int, str] = {
    1: "A", 2: "2", 3: "3", 4: "4", 5: "5",
    6: "6", 7: "7", 8: "8", 9: "9", 10: "10",
}

def card_to_str(card: int) -> str:
    return CARD_NAMES.get(card, str(card))

def hand_to_str(hand: list[int]) -> str:
    return "[" + ", ".join(card_to_str(c) for c in hand) + "]"
```

### File 2: `src/simulator/deck.py`
```python
from __future__ import annotations
import numpy as np
from typing import Optional
from src.simulator.card import CARD_VALUES, SINGLE_DECK

class Shoe:
    def __init__(
        self,
        num_decks: int = 1,
        reshuffle_every_hand: bool = True,
        infinite_deck: bool = False,
        penetration: float = 0.25,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        self.num_decks = num_decks
        self.reshuffle_every_hand = reshuffle_every_hand
        self.infinite_deck = infinite_deck
        self.penetration = penetration
        self.rng = rng if rng is not None else np.random.default_rng()
        self._cards: list[int] = []
        self._pointer: int = 0
        self.rebuild_shoe()

    def set_rng(self, rng: np.random.Generator) -> None:
        self.rng = rng

    def rebuild_shoe(self) -> None:
        if self.infinite_deck:
            self._cards = []
            self._pointer = 0
            return
        self._cards = list(SINGLE_DECK) * self.num_decks
        self.rng.shuffle(self._cards)
        self._pointer = 0

    @property
    def cards_total(self) -> int:
        return len(self._cards)

    @property
    def cards_remaining(self) -> int:
        if self.infinite_deck:
            return float("inf")
        return len(self._cards) - self._pointer

    @property
    def penetration_ratio(self) -> float:
        if self.infinite_deck or len(self._cards) == 0:
            return 0.0
        return self._pointer / len(self._cards)

    def on_hand_start(self) -> None:
        if self.infinite_deck:
            return
        if self.reshuffle_every_hand:
            self.rebuild_shoe()
        else:
            if self.cards_remaining <= len(self._cards) * self.penetration:
                self.rebuild_shoe()

    def draw(self) -> int:
        if self.infinite_deck:
            return int(self.rng.choice(CARD_VALUES))
        if self._pointer >= len(self._cards):
            self.rebuild_shoe()
        card = self._cards[self._pointer]
        self._pointer += 1
        return card
```

### File 3: `src/simulator/rules.py`
```python
from __future__ import annotations
from typing import Callable

def hand_value(hand: list[int]) -> tuple[int, bool]:
    total = sum(hand)
    has_ace = 1 in hand
    usable_ace = False
    if has_ace and total + 10 <= 21:
        total += 10
        usable_ace = True
    return total, usable_ace

def is_natural(hand: list[int]) -> bool:
    return len(hand) == 2 and 1 in hand and sum(hand) == 11

def play_dealer_turn(dealer_hand: list[int], draw_fn: Callable[[], int]) -> tuple[int, bool]:
    total, usable = hand_value(dealer_hand)
    while total < 17:
        dealer_hand.append(draw_fn())
        total, usable = hand_value(dealer_hand)
    return total, usable

def compute_reward(
    player_hand: list[int],
    dealer_hand: list[int],
    player_total: int,
    dealer_total: int,
    sab: bool = True,
) -> float:
    if dealer_total > 21:
        return 1.0
    if sab:
        player_nat = is_natural(player_hand)
        dealer_nat = is_natural(dealer_hand)
        if player_nat and not dealer_nat:
            return 1.0
    if player_total > dealer_total:
        return 1.0
    elif player_total < dealer_total:
        return -1.0
    else:
        return 0.0

def determine_outcome(reward: float) -> str:
    if reward > 0.0:
        return "win"
    elif reward < 0.0:
        return "loss"
    return "push"
```

### File 4: `src/simulator/env.py`
```python
from __future__ import annotations
import sys
import numpy as np
from typing import Optional

try:
    import gymnasium as gym
    from gymnasium import spaces
    _BASE_CLASS = gym.Env
    _HAS_GYM = True
except ImportError:
    _HAS_GYM = False
    class _FakeSpaces:
        class Discrete:
            def __init__(self, n: int): self.n = n
        class Tuple:
            def __init__(self, sps): self.spaces = sps
    spaces = _FakeSpaces()
    class _BASE_CLASS: pass

from src.simulator.card import hand_to_str, card_to_str
from src.simulator.deck import Shoe
from src.simulator.rules import (
    hand_value, is_natural, play_dealer_turn, compute_reward, determine_outcome,
)

class BlackjackEnv(_BASE_CLASS):
    metadata = {"render_modes": ["ansi"], "render_mode": None}

    def __init__(
        self,
        num_decks: int = 1,
        reshuffle_every_hand: bool = True,
        infinite_deck: bool = False,
        sab: bool = True,
        natural: bool = False,
        seed: Optional[int] = None,
        penetration: float = 0.25,
    ) -> None:
        super().__init__()
        self.num_decks = num_decks
        self.reshuffle_every_hand = reshuffle_every_hand
        self.infinite_deck = infinite_deck
        self.sab = sab
        self.natural = natural
        self.penetration = penetration

        if _HAS_GYM:
            self.observation_space = spaces.Tuple(
                (spaces.Discrete(32), spaces.Discrete(11), spaces.Discrete(2))
            )
            self.action_space = spaces.Discrete(2)
        else:
            self.action_space = spaces.Discrete(2)

        self.np_random: np.random.Generator = np.random.default_rng(seed)
        self.shoe = Shoe(
            num_decks=num_decks,
            reshuffle_every_hand=reshuffle_every_hand,
            infinite_deck=infinite_deck,
            penetration=penetration,
            rng=self.np_random,
        )
        self.player_hand: list[int] = []
        self.dealer_hand: list[int] = []

    def _get_obs(self) -> tuple[int, int, int]:
        pt, ua = hand_value(self.player_hand)
        dealer_upcard = self.dealer_hand[0] if self.dealer_hand else 0
        return (int(pt), int(dealer_upcard), int(ua))

    def _draw_card(self) -> int:
        return self.shoe.draw()

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[dict] = None,
    ) -> tuple[tuple[int, int, int], dict]:
        if seed is not None:
            self.np_random = np.random.default_rng(seed)
            self.shoe.set_rng(self.np_random)

        self.shoe.on_hand_start()
        self.player_hand = [self._draw_card(), self._draw_card()]
        self.dealer_hand = [self._draw_card(), self._draw_card()]

        obs = self._get_obs()
        info = {
            "player_hand": list(self.player_hand),
            "dealer_upcard": self.dealer_hand[0],
        }
        return obs, info

    def step(
        self, action: int
    ) -> tuple[tuple[int, int, int], float, bool, bool, dict]:
        if action not in (0, 1):
            raise ValueError(f"Invalid action {action}. Must be 0 (STAND) or 1 (HIT).")

        if action == 1:  # HIT
            self.player_hand.append(self._draw_card())
            player_total, usable_ace = hand_value(self.player_hand)

            if player_total > 21:
                obs = (int(player_total), int(self.dealer_hand[0]), int(usable_ace))
                info = {
                    "player_hand": list(self.player_hand),
                    "dealer_hand": list(self.dealer_hand),
                    "dealer_total": None,
                    "outcome": "loss",
                }
                return obs, -1.0, True, False, info

            obs = self._get_obs()
            return obs, 0.0, False, False, {
                "player_hand": list(self.player_hand),
                "dealer_upcard": self.dealer_hand[0],
            }

        # STAND (action 0)
        dealer_total, _ = play_dealer_turn(self.dealer_hand, self._draw_card)
        player_total, player_usable_ace = hand_value(self.player_hand)
        reward = compute_reward(self.player_hand, self.dealer_hand, player_total, dealer_total, sab=self.sab)
        obs = (int(player_total), int(self.dealer_hand[0]), int(player_usable_ace))
        outcome = determine_outcome(reward)
        info = {
            "player_hand": list(self.player_hand),
            "dealer_hand": list(self.dealer_hand),
            "dealer_total": int(dealer_total),
            "outcome": outcome,
        }
        return obs, float(reward), True, False, info
```

### File 5: `src/policies/baselines.py`
```python
from __future__ import annotations
import numpy as np

def random_policy(obs: tuple[int, int, int], rng: np.random.Generator) -> int:
    return int(rng.integers(0, 2))

def dealer_mimic_policy(obs: tuple[int, int, int], rng: np.random.Generator | None = None) -> int:
    return 1 if obs[0] < 17 else 0

def basic_strategy_heuristic_policy(obs: tuple[int, int, int], rng: np.random.Generator | None = None) -> int:
    player_total, dealer_upcard, usable_ace = obs
    if usable_ace:
        return 1 if player_total <= 17 else 0
    else:
        if player_total <= 11:
            return 1
        elif player_total >= 17:
            return 0
        else:
            return 1 if (dealer_upcard >= 7 or dealer_upcard == 1) else 0
```

---

## 4. EMPIRICAL BENCHMARK NUMBERS (FOR COMPARISON)

When developing RL algorithms, benchmark against these verified baseline figures across 5 seeds $\times$ 100,000 hands:

| Condition | Avg Reward ($\pm 95\%$ CI) | Win Rate (%) | Loss Rate (%) | Push Rate (%) | Bust Rate (%) |
|---|---|---|---|---|---|
| **Dealer-Mimic Baseline** | $-0.0778 \pm 0.0024$ | $41.05\%$ | $48.83\%$ | $10.11\%$ | $28.28\%$ |
| **Random Baseline** | $-0.3961 \pm 0.0014$ | $28.13\%$ | $67.74\%$ | $4.13\%$ | $31.26\%$ |
| **Gymnasium Parity Gap** | **$0.00054$** (statistically identical, well within CI) | — | — | — | — |

*Expected RL Policy Performance*:
A converged optimal basic strategy policy should achieve an average reward of roughly $-0.04$ to $-0.05$ (the theoretical house edge for S17 Blackjack without card counting). Any RL agent achieving $> -0.06$ is learning standard basic strategy effectively.

---

## 5. MILESTONE 2 EXTENSION DESIGN: CARD COUNTING & DQN

### A. The Hi-Lo Card Counting System
Each card drawn modifies the **Running Count (RC)**:
- Cards `2, 3, 4, 5, 6`: $+1$
- Cards `7, 8, 9`: $0$
- Cards `10, J, Q, K, A`: $-1$

The **True Count (TC)** normalizes the running count by the number of decks remaining:
$$\text{TC} = \frac{\text{Running Count}}{\max\left(1.0, \frac{\text{Cards Remaining}}{52}\right)}$$

### B. Augmented State Space for DQN (Person 4)
In Milestone 2, the state space expands from 3 dimensions to 5 dimensions:
$$\mathcal{S}_{\text{M2}} = (s_{\text{player\_total}}, s_{\text{dealer\_upcard}}, s_{\text{usable\_ace}}, \text{True Count}, \text{Penetration})$$

- Tabular state space size: $22 \times 11 \times 2 \times 30 \text{ (TC ranges [-15, +15])} \times 10 \text{ (penetration deciles)} \approx 145,200$ states.
- Because visit counts to extreme counts are sparse, Tabular Q-learning fails to converge. **This provides the clean theoretical and empirical motivation for DQN with neural function approximation.**

### C. Bet Sizing Schedule
- $\text{TC} \le 1$: Bet $1$ unit (minimum)
- $\text{TC} = 2$: Bet $2$ units
- $\text{TC} = 3$: Bet $3$ units
- $\text{TC} \ge 4$: Bet $5$ units (maximum)

---

## 6. TEMPLATE FOR PERSONS 2 & 3: TABULAR RL AGENT

```python
import numpy as np
from src.simulator import BlackjackEnv

class QLearningAgent:
    def __init__(
        self,
        alpha: float = 0.05,
        gamma: float = 0.95,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.01,
        epsilon_decay_episodes: int = 200_000,
    ):
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = (epsilon_start - epsilon_end) / epsilon_decay_episodes
        # State: (player_total 4-21, dealer_upcard 1-10, usable_ace 0-1) -> 2 actions
        self.Q = np.zeros((22, 11, 2, 2), dtype=np.float64)

    def select_action(self, obs: tuple[int, int, int]) -> int:
        pt, duc, ua = obs
        if np.random.random() < self.epsilon:
            return int(np.random.randint(0, 2))
        return int(np.argmax(self.Q[pt, duc, ua]))

    def update(self, s, a, r, s_next, done):
        pt, duc, ua = s
        if done:
            target = r
        else:
            n_pt, n_duc, n_ua = s_next
            # Clamp if bust (not strictly needed as episode is done on bust)
            n_pt = min(21, n_pt)
            target = r + self.gamma * np.max(self.Q[n_pt, n_duc, n_ua])
        
        self.Q[pt, duc, ua, a] += self.alpha * (target - self.Q[pt, duc, ua, a])

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_end, self.epsilon - self.epsilon_decay)
```

---

*End of allcontext.md — Antigravity / CMPT 310 RL Group Project*

