"""
blackjack_env.py
================
Root-level backward compatibility module.
Delegates implementation directly to modular package `src.simulator`.
"""

from __future__ import annotations

import sys
import os

# Ensure project root is in path
_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.simulator import (
    BlackjackEnv,
    Shoe,
    make_environment,
    hand_value,
    is_natural,
    play_dealer_turn,
    compute_reward,
    determine_outcome,
    get_legal_actions,
    ACTION_STAND,
    ACTION_HIT,
    ACTION_DOUBLE,
    ACTION_NAMES,
    CARD_VALUES,
    SINGLE_DECK,
    HILO_VALUES,
    card_hilo_value,
    card_to_str,
    hand_to_str,
)
from src.validation.traces import play_sample_games, capture_example_traces

# Legacy / private aliases for backward compatibility with existing scripts
_hand_value = hand_value
_is_natural = is_natural

__all__ = [
    "BlackjackEnv",
    "Shoe",
    "make_environment",
    "hand_value",
    "_hand_value",
    "is_natural",
    "_is_natural",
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
    "play_sample_games",
    "capture_example_traces",
]

if __name__ == "__main__":
    print("Running BlackjackEnv from src.simulator ...\n")
    env = make_environment(seed=42)
    play_sample_games(env, num_games=5, seed=42)
