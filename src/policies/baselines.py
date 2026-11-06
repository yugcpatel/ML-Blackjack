"""
src/policies/baselines.py
=========================
Baseline behavioral policies for evaluation and benchmark comparisons.
"""

from __future__ import annotations

import numpy as np


from src.baseline_policies import random_policy, dealer_mimic_policy


def basic_strategy_heuristic_policy(obs: tuple[int, int, int], rng: np.random.Generator | None = None) -> int:
    """
    Simplified standard Blackjack basic strategy:
    - With usable ace: HIT on soft <= 17, STAND on soft >= 18.
    - Without usable ace: HIT on total <= 11, HIT on 12-16 if dealer upcard >= 7, else STAND.
    """
    player_total, dealer_upcard, usable_ace = obs

    if usable_ace:
        # Soft totals
        return 1 if player_total <= 17 else 0
    else:
        # Hard totals
        if player_total <= 11:
            return 1
        elif player_total >= 17:
            return 0
        else:
            # 12 to 16
            if dealer_upcard >= 7 or dealer_upcard == 1:
                return 1
            else:
                return 0

