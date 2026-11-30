"""
src/policies/baselines.py
=========================
Baseline behavioral policies for evaluation and benchmark comparisons.
"""

from __future__ import annotations

import numpy as np


from src.baseline_policies import random_policy, dealer_mimic_policy, basic_strategy_policy


def basic_strategy_heuristic_policy(
    obs: tuple[int, int, int] | tuple,
    rng: np.random.Generator | None = None,
    legal: list[int] | None = None,
) -> int:
    """
    Standard S17 Blackjack basic strategy with doubling when legal.
    Delegates to canonical basic_strategy_policy in src.baseline_policies.
    """
    return basic_strategy_policy(obs[:3], rng=rng, legal=legal)

