"""
src/simulator/deck.py
=====================
Deck and Shoe management supporting infinite drawing, single-deck reshuffling,
and persistent multi-deck shoes with penetration thresholds.
"""

from __future__ import annotations

import sys
import os

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import numpy as np
from typing import Optional

from src.simulator.card import CARD_VALUES, SINGLE_DECK


class Shoe:
    """
    Card shoe supporting finite multi-deck shoes and infinite replacement drawing.

    Parameters
    ----------
    num_decks : int
        Number of standard 52-card decks in the shoe (default 1).
    reshuffle_every_hand : bool
        If True, re-builds and shuffles the full shoe on every hand reset.
        If False, persists the shoe across hands and reshuffles only when
        remaining cards fall below `penetration * total_cards`.
    infinite_deck : bool
        If True, draws cards uniformly with replacement from the 13 card values,
        mirroring Gymnasium Blackjack-v1 exact statistical behavior.
    penetration : float
        Fraction of shoe remaining that triggers a reshuffle in persistent mode (default 0.25).
    rng : np.random.Generator | None
        NumPy random generator instance for reproducible shuffling/sampling.
    """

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
        """Update the random number generator (e.g. on env.reset(seed))."""
        self.rng = rng

    def rebuild_shoe(self) -> None:
        """Reconstruct and shuffle a fresh finite shoe."""
        if self.infinite_deck:
            self._cards = []
            self._pointer = 0
            return

        self._cards = list(SINGLE_DECK) * self.num_decks
        self.rng.shuffle(self._cards)
        self._pointer = 0

    @property
    def cards_total(self) -> int:
        """Total capacity of the finite shoe."""
        return len(self._cards)

    @property
    def cards_remaining(self) -> int:
        """Number of undealt cards remaining in the shoe."""
        if self.infinite_deck:
            return float("inf")  # type: ignore[return-value]
        return len(self._cards) - self._pointer

    @property
    def penetration_ratio(self) -> float:
        """Fraction of shoe cards dealt so far (0.0 = fresh, 1.0 = empty)."""
        if self.infinite_deck or len(self._cards) == 0:
            return 0.0
        return self._pointer / len(self._cards)

    def on_hand_start(self) -> None:
        """Prepare the shoe for a new hand: reshuffles if configured or needed."""
        if self.infinite_deck:
            return

        if self.reshuffle_every_hand:
            self.rebuild_shoe()
        else:
            # Check if remaining cards dropped to or below penetration threshold
            if self.cards_remaining <= len(self._cards) * self.penetration:
                self.rebuild_shoe()

    def draw(self) -> int:
        """Draw one card from the shoe (or infinitely with replacement)."""
        if self.infinite_deck:
            return int(self.rng.choice(CARD_VALUES))

        # Finite shoe safeguard
        if self._pointer >= len(self._cards):
            self.rebuild_shoe()

        card = self._cards[self._pointer]
        self._pointer += 1
        return card
