# Milestone 1 - Person 1 Deliverables
## Custom Blackjack Simulator (BlackjackEnv)

**CMPT 310 Reinforcement Learning Group Project**
**Generated**: 2026-10-28 | **Seeds**: [42, 101, 2026, 777, 999] | **Hands/seed**: 100,000

---

## 1. Team Interface Contract Summary

### Installation / Import
```python
from src.simulator import BlackjackEnv
```

### Creating the Environment
```python
# Milestone 1 default (single deck, reshuffle every hand)
env = BlackjackEnv(num_decks=1, reshuffle_every_hand=True, infinite_deck=False, sab=True, seed=42)

# Milestone 2 / card-counting mode (persistent 6-deck shoe)
env_m2 = BlackjackEnv(num_decks=6, reshuffle_every_hand=False, penetration=0.25, infinite_deck=False, sab=True)
```

### Episode Loop
```python
obs, info = env.reset(seed=42)
player_total, dealer_upcard, usable_ace = obs
# obs types: plain int -> direct indexing works: Q[player_total][dealer_upcard][usable_ace]

done = False
while not done:
    action = agent_policy(obs)  # 0 = STAND, 1 = HIT
    obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated
```

---

## 2. Example Game Output

#### Scenario A: Natural Blackjack (Player Wins vs Non-Natural Dealer)
- **Seed**: 23
- **Player hand**: [1, 10] -> total = 21 (Natural)
- **Dealer upcard**: 6
- **Action**: STAND
- **Dealer hand**: [6, 9, 4] -> total = 19
- **Outcome**: WIN  |  Reward: +1.0
- **SAB Rule**: Player natural beats dealer non-natural 21

#### Scenario B: Usable Ace Converts 11 -> 1
- **Seed**: 291
- **Initial hand**: [1, 3] -> total = 14 (Ace counted as 11, usable_ace=1)
- **Dealer upcard**: 2
- **Step 1 - HIT**: Drawn card -> hand = [1, 3, 9] -> total = 13 (Ace now counted as 1, usable_ace=0)
- **Step 2 - STAND**: Dealer plays to 19
- **Dealer hand**: [2, 7, 10]
- **Outcome**: LOSS  |  Reward: -1.0

#### Scenario C: Player Bust
- **Seed**: 0
- **Initial hand**: [10, 9] -> total = 19
- **Dealer upcard**: 7
- **Actions** (HIT until terminal):
  - Step 1 HIT: hand=[10, 9, 5] -> total=24 **BUST!**
- **Dealer does NOT draw** (busting immediately terminates)
- **Outcome**: LOSS  |  Reward: -1.0

#### Scenario D: Dealer Bust (Player Wins)
- **Seed**: 28
- **Player hand**: [9, 10] -> total = 19
- **Dealer upcard**: 3
- **Action**: STAND
- **Dealer hand**: [3, 10, 10] -> total = 23 (**BUST!**)
- **Outcome**: WIN  |  Reward: +1.0

#### Scenario E: Push / Tie
- **Seed**: 31
- **Player hand**: [8, 10] -> total = 18
- **Dealer upcard**: 7
- **Action**: STAND
- **Dealer hand**: [7, 1] -> total = 18
- **Outcome**: PUSH  |  Reward: 0.0

---

## 3. Validation Comparison Table


### Policy: Random (50/50)
*5 seeds x 100,000 hands = 500,000 total hands per environment*

| Environment | Avg Reward (+/-95% CI) | Win % | Loss % | Push % | Bust % | Usable Ace % |
|---|---|---|---|---|---|---|
| Gymnasium Blackjack-v1 | -0.3946 +/- 0.0011 | 28.21+/-0.04 | 67.67+/-0.07 | 4.12+/-0.04 | 31.27+/-0.13 | 14.81+/-0.13 |
| Custom (Infinite Deck) | -0.3961 +/- 0.0014 | 28.13+/-0.08 | 67.74+/-0.09 | 4.13+/-0.08 | 31.26+/-0.15 | 14.86+/-0.07 |
| Custom (1-Deck Reshuffle) | -0.3900 +/- 0.0018 | 28.51+/-0.11 | 67.51+/-0.09 | 3.97+/-0.06 | 31.30+/-0.15 | 14.98+/-0.07 |

### Policy: Dealer-Mimic (HIT<17)
*5 seeds x 100,000 hands = 500,000 total hands per environment*

| Environment | Avg Reward (+/-95% CI) | Win % | Loss % | Push % | Bust % | Usable Ace % |
|---|---|---|---|---|---|---|
| Gymnasium Blackjack-v1 | -0.0773 +/- 0.0043 | 41.05+/-0.22 | 48.78+/-0.22 | 10.17+/-0.10 | 28.24+/-0.05 | 14.86+/-0.14 |
| Custom (Infinite Deck) | -0.0778 +/- 0.0024 | 41.05+/-0.13 | 48.83+/-0.13 | 10.11+/-0.09 | 28.28+/-0.07 | 14.75+/-0.15 |
| Custom (1-Deck Reshuffle) | -0.0777 +/- 0.0011 | 41.19+/-0.05 | 48.96+/-0.11 | 9.85+/-0.14 | 28.36+/-0.12 | 14.98+/-0.07 |

**Interpretation**:
- Difference between Custom Infinite and Gymnasium under Dealer-Mimic: 0.00054 (statistically indistinguishable within 95% CI).

---

## 4. Person 1 Bullet Points (for 1-Page Report)

- **Modular, Gymnasium-Compatible Simulator**: Built `BlackjackEnv` in `src/simulator/` matching the Gymnasium API, supporting infinite draw, single-deck reshuffle, and persistent shoe modes with casino S17 rules and Sutton & Barto natural blackjack rules (`sab=True`).
- **Rigorous Edge-Case Validation**: 55 unit tests verify usable ace conversions (11 -> 1), player bust termination without dealer draw, dealer soft 17 stand logic, natural 21 ties/wins, deck penetration reshuffling, and deterministic seeding (100% pass rate).
- **Gymnasium Parity Verification**: Validated across 500,000 hands over 5 seeds; Custom Infinite matches Gymnasium `Blackjack-v1` to within **0.00054** average reward (-0.0778 +/- 0.0024 vs -0.0773 +/- 0.0043), statistically indistinguishable.

---

## 5. Draft Sections for Milestone 1 Rubric

### Project Summary
This project investigates whether deep reinforcement learning (DQN with a 6-deck persistent card-counting state) demonstrates measurable, statistically significant performance gains over tabular Q-learning in Blackjack, using a custom Gymnasium-compatible simulator that faithfully implements casino S17 rules. Milestone 1 delivers a validated, seeded `BlackjackEnv` (verified against Gymnasium `Blackjack-v1` to within 0.00054 average reward) plus the complete team interface contract enabling parallel work by all four members. Milestone 2 will scale to a 6-deck persistent shoe where the state space (running count, true count, deck penetration) grows beyond tabular tractability, providing a controlled, rigorous setting to demonstrate DQN's advantage.

### Any Project Changes
1. **Milestone 2 Refocus - Card Counting & Variable Bet Sizing**: Elevated card counting to our primary research question. The agent will learn a count-aware policy in a persistent 6-deck shoe where running count and true count expand the state space beyond $10^5$ states, making tabular Q-learning intractable and empirically justifying DQN.
2. **Multi-Seed Confidence Intervals**: Replaced single-run point estimates with 95% confidence intervals across 5 independent seeds (N = 100,000 hands/seed) to make empirical claims statistically rigorous.
3. **Standardized Natural Blackjack Rule**: Formally adopted Sutton & Barto (`sab=True`, `natural=False`) rules where natural blackjack pays +1.0 and beats dealer 3-card 21s, matching Chapter 5 of Sutton & Barto.

---

## 6. Raw Validation Numbers (All Seeds)

| Env | Policy | Metric | Seed 42 | Seed 101 | Seed 2026 | Seed 777 | Seed 999 | Mean | 95% CI |
|---|---|---|---|---|---|---|---|---|---|
| Custom Infinite | DM | Avg Reward | -0.0797 | -0.0736 | -0.0763 | -0.0798 | -0.0796 | -0.0778 | +/-0.0024 |
| Gymnasium | DM | Avg Reward | -0.0802 | -0.0813 | -0.0810 | -0.0718 | -0.0721 | -0.0773 | +/-0.0043 |
| Custom 1-Deck | DM | Avg Reward | -0.0769 | -0.0766 | -0.0776 | -0.0798 | -0.0775 | -0.0777 | +/-0.0011 |
