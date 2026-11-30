
from __future__ import annotations

from typing import Callable

import numpy as np

State = tuple[int, int, int]
Policy = Callable[[State, np.random.Generator], int]
STAND, HIT, DOUBLE = 0, 1, 2


def random_policy(state: State, rng: np.random.Generator | None = None) -> int:
    """Choose uniformly between hit and stand; pass an RNG for reproducibility."""
    if rng is None:
        rng = np.random.default_rng()
    return int(rng.integers(2))


def dealer_mimic_policy(state: State, rng: np.random.Generator | None = None) -> int:
    """Hit below 17 and stand on both hard and soft 17 or higher."""
    return HIT if state[0] < 17 else STAND


def basic_strategy_policy(
    state: State | tuple,
    rng: np.random.Generator | None = None,
    legal: list[int] | None = None,
) -> int:
    """Total-dependent S17 basic strategy supporting DOUBLE when legal.

    If legal moves are provided and DOUBLE (2) is legal (e.g. opening 2-card hand),
    applies standard six-deck S17 doubling rules:
    - Hard 9 doubles against dealer 3–6.
    - Hard 10 doubles against dealer 2–9.
    - Hard 11 doubles against dealer 2–10 (hits vs Ace in S17).
    - Soft 13–14 (A,2–A,3) doubles against dealer 5–6.
    - Soft 15–16 (A,4–A,5) doubles against dealer 4–6.
    - Soft 17–18 (A,6–A,7) doubles against dealer 3–6.

    Otherwise (or after doubling is no longer legal), plays optimal hit/stand:
    - Hard 12 stands against 4–6; hard 13–16 stand against 2–6.
    - Soft 18 hits against 9, 10, or ace; soft 19+ always stand.
    """
    total, dealer, usable_ace = state[:3]

    if legal is not None and DOUBLE in legal:
        if usable_ace:
            double = (
                (total in (13, 14) and dealer in (5, 6))
                or (total in (15, 16) and 4 <= dealer <= 6)
                or (total in (17, 18) and 3 <= dealer <= 6)
            )
        else:
            double = (
                (total == 9 and 3 <= dealer <= 6)
                or (total == 10 and 2 <= dealer <= 9)
                or (total == 11 and 2 <= dealer <= 10)
            )
        if double:
            return DOUBLE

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


def basic_strategy_action(
    obs: tuple,
    legal: list[int],
    rng: np.random.Generator | None = None,
) -> int:
    """Convenience alias for S17 basic strategy with legal move constraints."""
    return basic_strategy_policy(obs[:3], rng=rng, legal=legal)
