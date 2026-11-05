"""S17 policies: state = (total, upcard, usable ace); 0 = stand, 1 = hit."""

from __future__ import annotations

from typing import Callable

import numpy as np

State = tuple[int, int, int]
Policy = Callable[[State, np.random.Generator], int]
STAND, HIT = 0, 1


def random_policy(state: State, rng: np.random.Generator | None = None) -> int:
    """Choose uniformly between hit and stand; pass an RNG for reproducibility."""
    if rng is None:
        rng = np.random.default_rng()
    return int(rng.integers(2))


def dealer_mimic_policy(state: State, rng: np.random.Generator | None = None) -> int:
    """Hit below 17 and stand on both hard and soft 17 or higher."""
    return HIT if state[0] < 17 else STAND


def basic_strategy_policy(state: State, rng: np.random.Generator | None = None) -> int:
    """Total-dependent S17 strategy restricted to hit/stand (no split/double).

    Hard 12 stands against 4–6; hard 13–16 stand against 2–6.
    Soft 18 hits against 9, 10, or ace; soft 19+ always stand.
    """
    total, dealer, usable_ace = state
    if usable_ace:
        if total <= 17:
            return HIT
        if total == 18:
            return HIT if dealer in (1, 9, 10) else STAND
        return STAND
    if total <= 11:
        return HIT
    if total == 12:
        return STAND if 4 <= dealer <= 6 else HIT
    if total <= 16:
        return STAND if 2 <= dealer <= 6 else HIT
    return STAND
