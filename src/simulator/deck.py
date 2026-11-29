"""
src/simulator/deck.py
=====================
Deck and Shoe management supporting infinite drawing, single-deck reshuffling,
and persistent multi-deck shoes with card counting (Hi-Lo) and exact card tracking.
"""

from __future__ import annotations

import sys
import os

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import numpy as np
from typing import Optional

from src.simulator.card import CARD_VALUES, SINGLE_DECK, card_hilo_value


class Shoe:
    """
    Card shoe supporting finite multi-deck shoes, card counting (Hi-Lo),
    exact remaining card tracking, and infinite replacement drawing.

    Parameters
    ----------
    num_decks : int
        Number of standard 52-card decks in the shoe (default 6 for M2, 1 for M1).
    reshuffle_every_hand : bool
        If True, re-builds and shuffles the full shoe on every hand reset.
        If False (default for M2), persists the shoe across hands and reshuffles
        only when remaining cards fall to or below `penetration * total_cards`.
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
        num_decks: int = 6,
        reshuffle_every_hand: bool = False,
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
        self._unrevealed_cards: list[int] = []

        # Card counting state
        self.running_count: int = 0
        # Rank counts remaining: index 1..10 (index 0 unused)
        self.rank_counts: list[int] = [0] * 11

        self.rebuild_shoe()

    def set_rng(self, rng: np.random.Generator) -> None:
        """Update the random number generator (e.g. on env.reset(seed))."""
        self.rng = rng

    def rebuild_shoe(self) -> None:
        """Reconstruct and shuffle a fresh finite shoe and reset card counts."""
        self._unrevealed_cards = []
        if self.infinite_deck:
            self._cards = []
            self._pointer = 0
            self.running_count = 0
            self.rank_counts = [0] * 11
            return

        self._cards = list(SINGLE_DECK) * self.num_decks
        self.rng.shuffle(self._cards)
        self._pointer = 0

        # Reset counts for fresh shoe
        self.running_count = 0
        # In a standard deck: ranks 1-9 have 4 per deck; rank 10 has 16 (10, J, Q, K)
        self.rank_counts = [0] * 11
        for rank in range(1, 10):
            self.rank_counts[rank] = 4 * self.num_decks
        self.rank_counts[10] = 16 * self.num_decks

    @property
    def cards_total(self) -> int:
        """Total capacity of the shoe in cards (e.g., 52 * 6 = 312)."""
        if self.infinite_deck:
            return float("inf")  # type: ignore[return-value]
        return len(self._cards)

    @property
    def cards_remaining(self) -> int:
        """Number of undealt cards remaining in the shoe."""
        if self.infinite_deck:
            return float("inf")  # type: ignore[return-value]
        return len(self._cards) - self._pointer

    @property
    def cards_unseen(self) -> int:
        """Number of unseen cards (undealt in shoe + unrevealed face-down on table)."""
        if self.infinite_deck:
            return float("inf")  # type: ignore[return-value]
        return (len(self._cards) - self._pointer) + len(self._unrevealed_cards)

    @property
    def decks_remaining(self) -> float:
        """Estimated number of 52-card decks remaining among unseen cards (minimum 0.5)."""
        if self.infinite_deck:
            return float(self.num_decks)
        return max(0.5, self.cards_unseen / 52.0)

    @property
    def penetration_ratio(self) -> float:
        """Fraction of shoe cards dealt so far (0.0 = fresh, 1.0 = empty)."""
        if self.infinite_deck or len(self._cards) == 0:
            return 0.0
        return self._pointer / len(self._cards)

    @property
    def true_count(self) -> float:
        """
        True count computed as Running Count / Decks Remaining.
        Returns 0.0 in infinite deck mode.
        """
        if self.infinite_deck:
            return 0.0
        return self.running_count / self.decks_remaining

    @property
    def true_count_binned(self) -> int:
        """
        True count rounded to the nearest integer and clamped to the range [-6, +6].
        Provides 13 discrete bins (-6, -5, ..., 0, ..., +5, +6) for tabular and DQN state spaces.
        """
        if self.infinite_deck:
            return 0
        tc = round(self.true_count)
        return int(max(-6, min(6, tc)))

    @property
    def remaining_cards_tuple(self) -> tuple[int, ...]:
        """
        10-tuple representing the exact remaining count of each rank [1, 2, ..., 10] in the shoe.
        (Rank 1 is Ace, Ranks 2-9 are numbers, Rank 10 includes 10, J, Q, K).
        """
        if self.infinite_deck:
            # Theoretical infinite distribution
            return (4 * self.num_decks,) * 9 + (16 * self.num_decks,)
        return tuple(self.rank_counts[1:11])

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

    def draw(self, visible: bool = True) -> int:
        """
        Draw one card from the shoe.

        Parameters
        ----------
        visible : bool
            If True (default), the card is visible/exposed and counted immediately.
            If False (e.g. dealer's hole card), the card is drawn from the shoe
            but held unrevealed: it is NOT added to running_count or deducted from
            rank_counts until reveal_card() is called.
        """
        if self.infinite_deck:
            card = int(self.rng.choice(CARD_VALUES))
            if visible:
                self.reveal_card(card)
            else:
                self._unrevealed_cards.append(card)
            return card

        # Finite shoe safeguard
        if self._pointer >= len(self._cards):
            self.rebuild_shoe()

        card = self._cards[self._pointer]
        self._pointer += 1

        if visible:
            self.reveal_card(card)
        else:
            self._unrevealed_cards.append(card)

        return card

    def reveal_card(self, card: int) -> None:
        """
        Register a card as exposed/turned over.
        Adds its Hi-Lo value to running_count and deducts it from rank_counts.
        """
        if card in self._unrevealed_cards:
            self._unrevealed_cards.remove(card)
        self.running_count += card_hilo_value(card)
        if self.rank_counts[card] > 0:
            self.rank_counts[card] -= 1

    count_card = reveal_card
