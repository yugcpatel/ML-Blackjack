"""Monte Carlo agents for the Milestone 1 and 2 simulator rules."""

# Keep the original imports used by the M1 benchmarks and Q-learning.
from src.baseline_policies import Policy, State
from src.monte_carlo.monte_carlo_m1 import (
    TABLE_SHAPE,
    MonteCarloAgent,
    TrainingConfig,
    Transition,
    discounted_returns,
    generate_episode,
    train,
)

__all__ = [
    "TABLE_SHAPE",
    "MonteCarloAgent",
    "Policy",
    "State",
    "TrainingConfig",
    "Transition",
    "discounted_returns",
    "generate_episode",
    "train",
]
