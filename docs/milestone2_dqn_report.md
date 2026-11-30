# Milestone 2 report section: DQN

## Implementation

The Milestone 2 DQN is implemented in `src/dqn/dqn_m2.py` using PyTorch. Its
state encoder supports no card information, a binned Hi-Lo true count, and the
public exact remaining-card inventory. The agent masks illegal actions during
action selection and in the bootstrapped target, including DOUBLE after the
opening decision.

Count-aware training begins in the pre-deal betting phase. A DQN-side
public-card tracker counts the player's cards and dealer up-card when exposed,
and does not deduct the dealer's hole card from exact inventory or add it to
Hi-Lo until the dealer reveals it. The tracker accounts for the hidden card in
the unseen-card denominator.

## Evaluation protocol

The comparison uses the shared M2 environment: six decks, persistent shoe,
25% penetration, `sab=True`, DOUBLE enabled, and fixed one-unit wagers.
Conditions were evaluated on seeds `[42, 101, 2026, 777, 999]` with 100,000
hands per seed. The reported intervals are 95% confidence intervals across
seed-level mean returns, calculated as `1.96 × sample standard deviation /
sqrt(5)`. Returns are in base betting units per hand; DOUBLE changes the
payout.

Training budgets differ:

| Condition | Training hands per seed |
| --- | ---: |
| DQN: none, Hi-Lo, exact | 300,000 |
| Q-learning: none | 1,000,000 |
| Q-learning: Hi-Lo | 100,000 |
| Monte Carlo: none, Hi-Lo | 1,000,000 |

The full one-million-hand Q-learning Hi-Lo training run exceeded the permitted
execution budget, so that condition uses 100,000 training hands per seed.
Exact-card DQN is shown separately because the tabular agents do not represent
exact remaining-card states.

## Results

| Information | Agent | Mean return | 95% CI half-width |
| --- | --- | ---: | ---: |
| None | DQN | −0.0678 | 0.0092 |
| None | Q-learning | −0.0447 | 0.0028 |
| None | Monte Carlo | −0.0349 | 0.0032 |
| Hi-Lo | DQN | −0.0656 | 0.0080 |
| Hi-Lo | Q-learning | −0.1317 | 0.0094 |
| Hi-Lo | Monte Carlo | −0.0478 | 0.0029 |
| Exact | DQN | −0.0766 | 0.0084 |

All means are negative under the tested rules. Among the shared information
conditions, Monte Carlo had the highest (least negative) mean return in both
none and Hi-Lo. This is not a training-compute-matched result; the reduced
Q-learning Hi-Lo budget is an important limitation when interpreting it.

The figures are [agent returns](../results/dqn_m2/figures/agent_return_comparison_m2.png)
and [outcome rates](../results/dqn_m2/figures/outcome_rates_m2.png). The
per-seed summary is in
[`agent_comparison_m2.json`](../results/dqn_m2/agent_comparison_m2.json).
The figure-generation script is `src/dqn/plot_agent_comparison_m2.py`.

The [learning curves](../results/dqn_m2/figures/learning_curves_m2.png) show
training reward and DOUBLE rate, averaged across seeds with 95% confidence
bands. Training reward includes exploratory decisions, and each line ends at
its condition's training budget. The [none-information policy map](../results/dqn_m2/figures/policy_map_none_m2.png)
and [Hi-Lo count-zero policy map](../results/dqn_m2/figures/policy_map_hilo_tc_0_m2.png)
show greedy opening decisions from reference seed 42. Gray cells indicate
unvisited tabular states. Exact-card DQN is not projected onto a two-dimensional
map because its policy depends on the full rank inventory.

## Validation

The combined DQN, plot, Q-learning, and simulator Milestone 2 test run passed
all 86 tests, including the hidden-hole-card count checks. The figures were
regenerated from the saved per-seed evaluations, histories, and checkpoints,
then visually inspected.
