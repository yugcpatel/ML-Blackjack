"""Baseline action validity, S17 behavior, and independent strategy checks."""

from functools import cache

import numpy as np
import pytest

from baseline_policies import basic_strategy_policy, dealer_mimic_policy, random_policy
from train import make_environment


@pytest.mark.parametrize("state, expected", [
    ((11, 10, 0), 1), ((12, 2, 0), 1), ((12, 3, 0), 1),
    ((12, 4, 0), 0), ((12, 6, 0), 0), ((12, 7, 0), 1),
    ((13, 2, 0), 0), ((16, 6, 0), 0), ((16, 7, 0), 1),
    ((16, 1, 0), 1), ((17, 1, 0), 0), ((21, 10, 0), 0),
    ((17, 6, 1), 1), ((18, 2, 1), 0), ((18, 8, 1), 0),
    ((18, 9, 1), 1), ((18, 10, 1), 1), ((18, 1, 1), 1),
    ((19, 1, 1), 0), ((21, 10, 1), 0),
])
def test_basic_strategy_decisions(state, expected):
    assert basic_strategy_policy(state) == expected


def test_random_policy_reproducible_and_uniform():
    first, second = np.random.default_rng(19), np.random.default_rng(19)
    actions = [random_policy((16, 10, 0), first) for _ in range(10_000)]
    assert actions == [random_policy((16, 10, 0), second) for _ in actions]
    assert 0.47 < np.mean(actions) < 0.53


@pytest.mark.parametrize("policy", [random_policy, dealer_mimic_policy, basic_strategy_policy])
def test_baselines_return_valid_actions_over_observation_space(policy):
    env = make_environment()
    rng = np.random.default_rng(12)
    try:
        for total in range(4, 22):
            for dealer in range(1, 11):
                for ace in (False, True):
                    state = (total, dealer, int(ace))
                    assert env.observation_space.contains(state)
                    action = policy((total, dealer, ace), rng)
                    assert type(action) is int
                    assert env.action_space.contains(action)
    finally:
        env.close()


@pytest.mark.parametrize("hand, draws", [
    ([10, 6], True), ([1, 5], True),
    ([10, 7], False), ([1, 6], False),
    ([10, 8], False), ([1, 7], False),
])
def test_dealer_mimic_matches_actual_s17_dealer(hand, draws):
    from gymnasium.envs.toy_text.blackjack import sum_hand, usable_ace

    env = make_environment()
    try:
        env.reset(seed=12)
        dealer = env.unwrapped
        dealer.dealer = hand.copy()
        dealer.player = [10, 8]
        action = dealer_mimic_policy((sum_hand(hand), 10, int(usable_ace(hand))))
        assert action == int(draws)
        _, _, terminated, truncated, _ = env.step(0)
        assert terminated and not truncated
        assert (len(dealer.dealer) > len(hand)) == draws
    finally:
        env.close()


def test_basic_strategy_matches_independent_infinite_deck_returns():
    """Solve hit/stand expected returns, without consulting the policy's chart.

    This oracle is for natural=False, sab=False, independent draws, and S17.
    Dealer outcomes are integrated over the hidden card; each player action
    is compared by its full expected return, including usable-ace conversion.
    """
    cards = [(card, (4 if card == 10 else 1) / 13) for card in range(1, 11)]

    def draw(total, soft, card):
        if card == 1 and total + 11 <= 21:
            return total + 11, True
        total += card
        if soft and total > 21:
            return total - 10, False
        return total, soft

    @cache
    def dealer_outcomes(total, soft):
        if total >= 17:
            return {min(total, 22): 1.0}
        distribution = {}
        for card, probability in cards:
            for outcome, chance in dealer_outcomes(*draw(total, soft, card)).items():
                distribution[outcome] = distribution.get(outcome, 0) + probability * chance
        return distribution

    for upcard in range(1, 11):
        distribution = {}
        for hole_card, probability in cards:
            dealer_state = draw(11 if upcard == 1 else upcard, upcard == 1, hole_card)
            for outcome, chance in dealer_outcomes(*dealer_state).items():
                distribution[outcome] = distribution.get(outcome, 0) + probability * chance
        assert sum(distribution.values()) == pytest.approx(1)

        @cache
        def action_returns(total, soft):
            stand = sum(
                chance * (1 if outcome == 22 or total > outcome else -1 if total < outcome else 0)
                for outcome, chance in distribution.items()
            )
            hit = 0.0
            for card, probability in cards:
                next_total, next_soft = draw(total, soft, card)
                hit += probability * (
                    -1 if next_total > 21 else max(action_returns(next_total, next_soft))
                )
            return stand, hit

        for soft in (False, True):
            for total in range(12 if soft else 4, 22):
                values = action_returns(total, soft)
                state = (total, upcard, int(soft))
                assert values[basic_strategy_policy(state)] == pytest.approx(max(values)), state
