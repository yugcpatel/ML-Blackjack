"""
src/tests/conftest.py
=====================
Pytest fixtures for Blackjack test suites.
"""

import sys
import os
import pytest

# Ensure project root is on sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.simulator.env import BlackjackEnv


@pytest.fixture
def env_default():
    """Default single-deck environment with reshuffle every hand."""
    return BlackjackEnv(num_decks=1, reshuffle_every_hand=True, infinite_deck=False, seed=42)


@pytest.fixture
def env_infinite():
    """Infinite deck environment mirroring Gymnasium Blackjack-v1."""
    return BlackjackEnv(infinite_deck=True, sab=True, seed=42)


@pytest.fixture
def env_persistent():
    """Multi-deck persistent shoe environment for card counting."""
    return BlackjackEnv(num_decks=2, reshuffle_every_hand=False, seed=99)

