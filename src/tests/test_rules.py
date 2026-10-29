"""
src/tests/test_rules.py
=======================
Unit tests for hand valuation, Ace counting, natural 21s, dealer Soft-17, and rewards.
"""

import pytest
from src.simulator.rules import (
    hand_value,
    is_natural,
    play_dealer_turn,
    compute_reward,
    determine_outcome,
)


class TestHandValue:
    def test_no_ace(self):
        total, usable = hand_value([10, 7])
        assert total == 17
        assert usable is False

    def test_single_ace_as_11(self):
        total, usable = hand_value([1, 6])
        assert total == 17
        assert usable is True

    def test_single_ace_forced_to_1(self):
        total, usable = hand_value([1, 10, 5])
        assert total == 16
        assert usable is False

    def test_two_aces(self):
        total, usable = hand_value([1, 1])
        assert total == 12
        assert usable is True

    def test_three_aces(self):
        total, usable = hand_value([1, 1, 1])
        assert total == 13
        assert usable is True

    def test_ace_converts_on_bust_risk(self):
        total, usable = hand_value([1, 9, 5])
        assert total == 15
        assert usable is False

    def test_natural_blackjack(self):
        total, usable = hand_value([1, 10])
        assert total == 21
        assert usable is True

    def test_bust_value_returned(self):
        total, usable = hand_value([10, 10, 5])
        assert total == 25
        assert usable is False

    def test_soft_17(self):
        total, usable = hand_value([1, 6])
        assert total == 17
        assert usable is True

    def test_hard_17(self):
        total, usable = hand_value([10, 7])
        assert total == 17
        assert usable is False


class TestIsNatural:
    def test_ace_and_ten_is_natural(self):
        assert is_natural([1, 10]) is True

    def test_ten_and_ace_is_natural(self):
        assert is_natural([10, 1]) is True

    def test_three_card_21_not_natural(self):
        assert is_natural([1, 10, 10]) is False

    def test_two_card_non_21_not_natural(self):
        assert is_natural([5, 6]) is False

    def test_two_tens_not_natural(self):
        assert is_natural([10, 10]) is False


class TestDealerSoft17:
    def test_dealer_stands_on_soft_17(self):
        hand = [1, 6]  # soft 17
        # draw_fn should not be called if dealer stands
        draw_fn = lambda: 10
        total, usable = play_dealer_turn(hand, draw_fn)
        assert total == 17
        assert usable is True
        assert len(hand) == 2

    def test_dealer_hits_on_soft_16(self):
        hand = [1, 5]  # soft 16
        draw_queue = [3]  # draws 3 -> [1, 5, 3] = 19
        total, usable = play_dealer_turn(hand, draw_queue.pop)
        assert total == 19
        assert len(hand) == 3

    def test_dealer_ace_converts_to_avoid_bust(self):
        hand = [1, 4]  # soft 15 -> hits
        draw_queue = [8, 5]  # [1, 4, 8] -> soft 23 -> hard 13 -> draws 5 -> 18
        draw_queue.reverse()
        total, usable = play_dealer_turn(hand, draw_queue.pop)
        assert total == 18
        assert usable is False


class TestRewards:
    def test_dealer_bust_player_wins(self):
        assert compute_reward([10, 8], [10, 6, 10], 18, 26) == 1.0

    def test_player_higher_wins(self):
        assert compute_reward([10, 10], [10, 7], 20, 17) == 1.0

    def test_dealer_higher_loses(self):
        assert compute_reward([10, 7], [10, 10], 17, 20) == -1.0

    def test_tie_is_push(self):
        assert compute_reward([10, 8], [10, 8], 18, 18) == 0.0

    def test_player_natural_vs_dealer_non_natural_21_sab(self):
        assert compute_reward([1, 10], [7, 4, 10], 21, 21, sab=True) == 1.0

    def test_both_natural_is_push(self):
        assert compute_reward([1, 10], [1, 10], 21, 21, sab=True) == 0.0

    def test_outcome_strings(self):
        assert determine_outcome(1.0) == "win"
        assert determine_outcome(-1.0) == "loss"
        assert determine_outcome(0.0) == "push"

