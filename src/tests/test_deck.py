"""
src/tests/test_deck.py
======================
Unit tests for shoe creation, card distribution, infinite vs finite mode,
reshuffling, penetration thresholds, and deterministic seeding.
"""

from collections import Counter
import numpy as np
from src.simulator.deck import Shoe
from src.simulator.env import BlackjackEnv


class TestDeckManagement:
    def test_single_deck_card_counts(self):
        shoe = Shoe(num_decks=1, reshuffle_every_hand=True, infinite_deck=False)
        assert shoe.cards_total == 52
        c = Counter(shoe._cards)
        for rank in range(1, 10):
            assert c[rank] == 4, f"Rank {rank} count {c[rank]} != 4"
        assert c[10] == 16, f"Rank 10 count {c[10]} != 16"

    def test_two_deck_shoe_size(self):
        shoe = Shoe(num_decks=2, reshuffle_every_hand=True, infinite_deck=False)
        assert shoe.cards_total == 104

    def test_reshuffle_every_hand_resets_pointer(self, env_default):
        env_default.reset(seed=1)
        assert env_default.shoe._pointer == 4  # 4 initial cards dealt

    def test_persistent_shoe_pointer_advances(self, env_persistent):
        env_persistent.reset(seed=99)
        ptr1 = env_persistent.shoe._pointer
        env_persistent.reset()  # without reseed, persistent shoe continues
        ptr2 = env_persistent.shoe._pointer
        assert ptr2 > ptr1, "Shoe pointer did not advance in persistent mode"

    def test_shoe_reshuffle_when_low(self):
        shoe = Shoe(num_decks=1, reshuffle_every_hand=False, penetration=0.25)
        # Advance pointer past 75% dealt
        shoe._pointer = int(shoe.cards_total * 0.76)
        shoe.on_hand_start()
        assert shoe._pointer == 0, "Shoe failed to reshuffle when below penetration"

    def test_deterministic_seed_produces_same_hand(self, env_default):
        obs1, info1 = env_default.reset(seed=123)
        hand1 = list(env_default.player_hand)

        obs2, info2 = env_default.reset(seed=123)
        hand2 = list(env_default.player_hand)

        assert obs1 == obs2
        assert hand1 == hand2

    def test_infinite_deck_cards_remaining(self):
        shoe = Shoe(infinite_deck=True)
        assert shoe.cards_remaining == float("inf")
        card = shoe.draw()
        assert 1 <= card <= 10

