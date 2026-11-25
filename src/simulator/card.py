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

# Hi-Lo Card Counting Values:
# 2, 3, 4, 5, 6  -> +1 (low cards favor the player when removed)
# 7, 8, 9        ->  0 (neutral cards)
# 10, J, Q, K, A -> -1 (high cards favor the dealer when removed)
HILO_VALUES: dict[int, int] = {
    1: -1,   # Ace
    2: +1,
    3: +1,
    4: +1,
    5: +1,
    6: +1,
    7: 0,
    8: 0,
    9: 0,
    10: -1,  # 10, J, Q, K
}


def card_hilo_value(card: int) -> int:
    """Return the Hi-Lo counting point value for a card (-1, 0, or +1)."""
    return HILO_VALUES.get(card, 0)


def card_to_str(card: int) -> str:
    """Return human-readable representation of a card integer (1 -> 'A', 10 -> '10')."""
    return CARD_NAMES.get(card, str(card))


def hand_to_str(hand: list[int]) -> str:
    """Format a list of card integers into a readable hand string, e.g., '[A, 10]'."""
    return "[" + ", ".join(card_to_str(c) for c in hand) + "]"
