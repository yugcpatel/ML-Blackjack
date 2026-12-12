"""Tests for the optional casino 3:2 payout for a natural blackjack (natural=True)."""

import pytest

from src.simulator import make_environment
from src.simulator.rules import compute_reward, hand_value, is_natural

NATURAL = [1, 10]


def reward(player, dealer, **kwargs):
    return compute_reward(player, dealer, hand_value(player)[0], hand_value(dealer)[0], **kwargs)


def test_natural_pays_one_and_a_half_when_turned_on():
    assert reward(NATURAL, [10, 7], natural=True) == pytest.approx(1.5)


def test_natural_pays_one_by_default():
    assert reward(NATURAL, [10, 7]) == pytest.approx(1.0)


def test_payout_scales_with_the_bet():
    assert reward(NATURAL, [10, 7], natural=True, bet=4.0) == pytest.approx(6.0)


def test_two_naturals_still_push():
    assert reward(NATURAL, [10, 1], natural=True) == 0.0


def test_natural_beats_three_card_21_at_three_to_two():
    assert reward(NATURAL, [5, 6, 10], natural=True) == pytest.approx(1.5)


def test_natural_is_paid_three_to_two_even_if_the_dealer_busts():
    # The dealer's final hand is a bust; the natural must still pay 1.5, not 1.0.
    assert reward(NATURAL, [10, 6, 9], natural=True) == pytest.approx(1.5)


def test_other_hands_are_unchanged_by_the_setting():
    for player, dealer in ([[10, 9], [10, 7]], [[10, 6], [10, 7]], [[10, 7], [10, 7]], [[10, 5], [10, 6, 9]]):
        assert reward(player, dealer, natural=True) == reward(player, dealer)


def test_environment_pays_three_to_two_only_on_naturals():
    # Same seed and same moves: the two games deal identical cards.
    plain = make_environment(seed=11)
    casino = make_environment(seed=11, natural=True)
    naturals = 0
    for _ in range(3000):
        obs_a, _ = plain.reset()
        obs_b, _ = casino.reset()
        assert obs_a == obs_b
        _, r_a, _, _, info = plain.step(0)       # always stand
        _, r_b, _, _, _ = casino.step(0)
        player = info["player_hand"]
        if is_natural(player) and not is_natural(info["dealer_hand"]):
            naturals += 1
            assert (r_a, r_b) == (1.0, 1.5)
        else:
            assert r_a == r_b
    assert naturals > 50
