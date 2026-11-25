"""
src/simulator/factory.py
========================
Standardized shared environment factory for Milestone 2.
Ensures the entire team trains on identical casino rules and configurations.
"""

from __future__ import annotations

import sys
import os

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from typing import Optional
from src.simulator.env import BlackjackEnv

# Team-wide agreed defaults for Milestone 2:
DEFAULT_NUM_DECKS = 6
DEFAULT_RESHUFFLE_EVERY_HAND = False  # Persistent multi-deck shoe
DEFAULT_PENETRATION = 0.25           # Reshuffle when <= 25% remaining (75% dealt)
DEFAULT_SAB = True                   # Sutton & Barto natural rule
DEFAULT_NATURAL = False              # Natural pays 1.0 (standard S&B)
DEFAULT_ALLOW_DOUBLE = True          # DOUBLE action enabled
DEFAULT_ALLOWED_BETS = [1, 2, 3, 4, 5]


def make_environment(
    num_decks: int = DEFAULT_NUM_DECKS,
    reshuffle_every_hand: bool = DEFAULT_RESHUFFLE_EVERY_HAND,
    penetration: float = DEFAULT_PENETRATION,
    sab: bool = DEFAULT_SAB,
    natural: bool = DEFAULT_NATURAL,
    card_info: str = "none",
    allow_double: bool = DEFAULT_ALLOW_DOUBLE,
    enable_bet_step: bool = False,
    allowed_bets: Optional[list[float | int]] = None,
    seed: Optional[int] = None,
) -> BlackjackEnv:
    """
    Standard factory function to create a configured BlackjackEnv.

    Every team member should import and instantiate their environment using this
    function to ensure identical rules across all experiments.

    Parameters
    ----------
    num_decks : int
        Number of decks (default 6).
    reshuffle_every_hand : bool
        Whether to reshuffle every hand (default False for persistent shoe).
    penetration : float
        Penetration threshold for reshuffle (default 0.25).
    sab : bool
        Sutton & Barto natural blackjack rule (default True).
    natural : bool
        If True pays +1.5, False pays +1.0 (default False).
    card_info : str
        Information level: "none" (M1 default), "hilo" (binned TC), "exact" (inventory).
    allow_double : bool
        Whether DOUBLE action is active (default True).
    enable_bet_step : bool
        Whether the hand begins with a pre-deal betting phase (default False).
    allowed_bets : list | None
        Allowed bet amounts when enable_bet_step is True.
    seed : int | None
        Optional RNG seed.

    Returns
    -------
    BlackjackEnv
    """
    return BlackjackEnv(
        num_decks=num_decks,
        reshuffle_every_hand=reshuffle_every_hand,
        infinite_deck=False,
        sab=sab,
        natural=natural,
        seed=seed,
        penetration=penetration,
        card_info=card_info,
        allow_double=allow_double,
        enable_bet_step=enable_bet_step,
        allowed_bets=allowed_bets if allowed_bets is not None else DEFAULT_ALLOWED_BETS,
    )
