"""
src/simulator package
=====================
Modular Blackjack simulation components.
"""

from src.simulator.card import (
    CARD_VALUES,
    SINGLE_DECK,
    HILO_VALUES,
    card_hilo_value,
    card_to_str,
    hand_to_str,
)
from src.simulator.deck import Shoe
from src.simulator.rules import (
    ACTION_STAND,
    ACTION_HIT,
    ACTION_DOUBLE,
    ACTION_NAMES,
    hand_value,
    is_natural,
    play_dealer_turn,
    compute_reward,
    determine_outcome,
    get_legal_actions,
)
from src.simulator.env import BlackjackEnv
from src.simulator.factory import make_environment

__all__ = [
    "BlackjackEnv",
    "Shoe",
    "make_environment",
    "hand_value",
    "is_natural",
    "play_dealer_turn",
    "compute_reward",
    "determine_outcome",
    "get_legal_actions",
    "ACTION_STAND",
    "ACTION_HIT",
    "ACTION_DOUBLE",
    "ACTION_NAMES",
    "CARD_VALUES",
    "SINGLE_DECK",
    "HILO_VALUES",
    "card_hilo_value",
    "card_to_str",
    "hand_to_str",
]
