"""
src/simulator/card.py
=====================
Card constants, rank definitions, and valuation helpers for the Blackjack simulator.
"""

from __future__ import annotations

# Standard 13 card values per suit in standard Blackjack:
# Ace = 1 (can dynamically count as 11), 2-9 at face value, 10/J/Q/K all count as 10.
CARD_VALUES = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 10, 10, 10]

# Standard single-deck composition (4 suits x 13 cards = 52 cards)
SINGLE_DECK = CARD_VALUES * 4

# Readable string mapping for printing hands and debug logs
CARD_NAMES: dict[int, str] = {
    1: "A",
    2: "2",
    3: "3",
    4: "4",
    5: "5",
    6: "6",
    7: "7",
    8: "8",
    9: "9",
    10: "10",
}


def card_to_str(card: int) -> str:
    """Return human-readable representation of a card integer (1 -> 'A', 10 -> '10')."""
    return CARD_NAMES.get(card, str(card))


def hand_to_str(hand: list[int]) -> str:
    """Format a list of card integers into a readable hand string, e.g., '[A, 10]'."""
    return "[" + ", ".join(card_to_str(c) for c in hand) + "]"

