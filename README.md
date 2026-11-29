# Blackjack RL — CMPT 310

Custom Blackjack simulator, baseline policies, and first-visit Monte Carlo control.

## Setup

Run commands from the repository root. Tested with Python 3.12.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`.
Gymnasium is used by the shared simulator API and validation suite; MC uses
the custom simulator for all game logic.

## Simulator

Training and evaluation use Yug's `src.simulator.BlackjackEnv` with these defaults:

- One 52-card deck, drawn without replacement and reshuffled before every hand (Milestone 1 default).
- Dealer stands on hard and soft 17 (S17).
- `sab=True`, `natural=False`: wins pay +1, losses −1, and ties 0. A player
  natural beats a non-natural dealer 21; two naturals tie.
- Hit and stand only; no splitting, doubling, or surrender (when `allow_double=False`).

### Milestone 2 Upgrades & Shared Environment Factory
For Milestone 2, use the standardized shared factory function:
```python
from src.simulator import make_environment, ACTION_STAND, ACTION_HIT, ACTION_DOUBLE

# Team standard: 6 decks, persistent shoe, DOUBLE action enabled, S17, sab=True
env = make_environment(
    num_decks=6,
    reshuffle_every_hand=False,
    penetration=0.25,
    allow_double=True,
    card_info="none",        # Options: "none" (3-tuple),"hilo" (4-tuple), "exact" (inventory)
    enable_bet_step=False,   # True to enable pre-deal count-based bet sizing
    seed=42,
)
```

State is `(player_total, dealer_upcard, usable_ace)` (in `"none"` mode). Dealer ace is `1`, and
`usable_ace` is `1` when an ace counts as 11. Actions are:
- `0 = STAND`
- `1 = HIT`
- `2 = DOUBLE` (pays $\pm 2\times$ bet; only legal on opening 2-card hand; check `info["legal_actions"]`)

```python
from src.simulator import BlackjackEnv

env = BlackjackEnv(
    num_decks=1, reshuffle_every_hand=True, infinite_deck=False,
    sab=True, natural=False,
)
state, info = env.reset(seed=42)
done = False
while not done:
    action = 1 if state[0] < 17 else 0  # Dealer-mimic example
    state, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated
env.close()
```

The simulator also supports infinite draws and persistent shoes. Use the same
environment settings across algorithms when comparing results.

## Train and evaluate Monte Carlo

```bash
python -m src.train --episodes 1000000 --epsilon 0.1 --gamma 1.0 --seed 42 \
  --eval-episodes 200000 --eval-seed 2026 --output-dir results
```

The saved run and CLI defaults use 1,000,000 training hands and 200,000
evaluation hands, matching the Q-learning run; see `python -m src.train --help` for options.

MC learns with a fixed epsilon-greedy policy. Evaluation uses the greedy policy
and compares it with random, dealer-mimic, and basic-strategy baselines from
`src/baseline_policies.py`. Basic strategy is a fixed hit/stand heuristic and
does not account for finite-deck composition.

Each run writes these files to `--output-dir`, replacing existing files:

| File | Contents |
| --- | --- |
| `monte_carlo.npz` | Q-table, visit counts, and training metadata |
| `training_config.json` | Training settings, simulator rules, versions, and timing |
| `training_history.csv` | Reward averages during training, with exploration enabled |
| `preliminary_results.json` | Evaluation counts, rates, and average rewards for each policy |

To evaluate a saved agent without training:

```bash
python -m src.train --evaluate-only results/monte_carlo.npz \
  --eval-episodes 200000 --eval-seed 2026 --output-dir results/recheck
```

Evaluation requires the same simulator rules as training. Older Gymnasium
checkpoints and checkpoints with incompatible rules must be retrained. The saved
run uses the custom simulator; results are preliminary and use a single seed. For
MC/Q-learning plots, match environment rules, evaluation budgets, and seeds.
Equal seeds do not guarantee identical hands across policies.

## Figures

Adapted from the team's `plot_q_learning.py`:

```bash
python -m src.plot_monte_carlo --results-dir results
```

Saves `results/figures/learning_curve.png` and `policy_heatmap.png`. The heatmap
shows the greedy MC policy, basic strategy, and their differences for hard and
soft hands. Use `--figures-dir` to save figures elsewhere.

## Milestone 2 DQN comparison

The PyTorch DQN accepts `none`, Hi-Lo, and exact remaining-card observations,
uses the simulator's legal-action list for STAND/HIT/DOUBLE masking, and can
learn a 1–5 unit bet before cards are dealt. Run the multi-seed comparison with:

```bash
python -m src.dqn.train_dqn_m2
```

By default this trains five seeds for 1,000,000 hands each, evaluates 100,000
hands per trained seed, and writes model checkpoints and result/config/history
files. Use `--episodes`, `--eval-episodes`, `--train-seeds`, `--eval-seeds`,
`--models`, and `--output-dir` to adjust the run.

To match the existing three-seed Milestone 2 Q-learning runs and create the
requested comparison results and figures:

```bash
python -m src.dqn.train_dqn_m2 --models dqn_none_fixed_bet --skip-q \
  --episodes 3000000 --eval-episodes 200000 \
  --train-seeds 1 2 3 --eval-seeds 2026 2026 2026 \
  --log-every 100000 --output-dir results/dqn_m2
python -m src.dqn.plot_dqn_m2
```

The plotting command reads the saved Q-learning runs under
`results/q_learning_m2/seed1..seed3`, writes the combined
`results/dqn_m2/dqn_m2_results.json`, and saves reward, learning-curve, and
policy-comparison figures under `results/dqn_m2/figures/`. Monte Carlo is
excluded here because the available Monte Carlo checkpoint uses Milestone 1
rules (one deck, hit/stand only), not the Milestone 2 game.

The current saved comparison uses 300,000 DQN training hands per seed versus
3,000,000 Q-learning hands per seed, with 200,000 evaluation hands for both.
The figures and JSON report state this budget difference; treat the result as
preliminary rather than a training-budget-matched algorithm comparison.

The Q-learning implementation currently supports only `card_info="none"` and
fixed one-unit bets; the report compares it only with the DQN's none-information,
fixed-bet run. DQN learned-bet results are reported separately. For count-aware
DQN runs, training starts before the deal and a DQN-side tracker builds public
Hi-Lo/exact features from exposed cards. This avoids using the simulator's
post-deal count of the dealer's hidden card without modifying the simulator.

## Tests and simulator validation

```bash
python -m pytest -q
python -m src.validate_simulator
```

The validation command compares the custom simulator with Gymnasium and writes
[test_results/milestone1_person1_deliverables.md](test_results/milestone1_person1_deliverables.md).
See that report for the detailed simulator benchmarks.

## Code

- `src/simulator/`: deck, hand rules, and environment implementation.
- `src/baseline_policies.py`: baseline policies for MC comparisons; use these
  rather than the older policies in `src/policies/`.
- `src/monte_carlo.py`: MC updates and agent save/load.
- `src/train.py`: training and evaluation CLI.
- `src/plot_monte_carlo.py`: learning curve and policy heatmap.
- `src/tests/` and `src/validation/`: tests and simulator validation tools.
