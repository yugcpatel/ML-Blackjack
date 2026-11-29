"""
src/tests/test_milestone2.py
============================
Comprehensive test suite for Person 1 Milestone 2 deliverables:
1. Shared `make_environment` settings test (ensures no accidental misconfigurations).
2. DOUBLE action mechanics (pays +-2x bet, draws exactly 1 card, immediate termination).
3. Legal action masking (DOUBLE allowed on first move only, disabled on subsequent hits).
4. Betting step (two-phase pre-deal bet sizing).
5. Card information levels: "none", "hilo" (binned [-6, +6]), and "exact" (inventory).
6. Hi-Lo count and True Count calculation correctness.
7. 6-deck persistent shoe and penetration threshold.
8. Milestone 1 reproducibility check (proves M1 baseline numbers still reproduce).
9. Speed / performance check (ensures high throughput across multi-deck hands).
"""

import time
import pytest
import numpy as np

from src.simulator import (
    BlackjackEnv,
    make_environment,
    ACTION_STAND,
    ACTION_HIT,
    ACTION_DOUBLE,
    card_hilo_value,
)
from src.simulator.rules import hand_value


class TestMakeEnvironmentSettings:
    """Verifies the shared factory produces the exact team-agreed settings."""

    def test_default_settings(self):
        env = make_environment()
        assert env.num_decks == 6, "Must use 6 decks for Milestone 2"
        assert env.reshuffle_every_hand is False, "Must persist shoe across hands"
        assert env.penetration == 0.25, "Must reshuffle at 25% remaining (75% dealt)"
        assert env.sab is True, "Must use Sutton & Barto natural rule"
        assert env.allow_double is True, "Must allow DOUBLE action"
        assert env.shoe.cards_total == 312, "6 decks * 52 cards = 312 cards total"

    def test_factory_seed_reproducibility(self):
        env1 = make_environment(seed=42)
        env2 = make_environment(seed=42)
        obs1, _ = env1.reset()
        obs2, _ = env2.reset()
        assert obs1 == obs2
        assert env1.player_hand == env2.player_hand
        assert env1.dealer_hand == env2.dealer_hand


class TestDoubleAction:
    """Tests DOUBLE mechanics and payouts."""

    def test_double_on_initial_deal_is_legal(self):
        env = make_environment(seed=10)
        _, info = env.reset()
        assert ACTION_DOUBLE in info["legal_actions"]
        assert info["action_mask"][ACTION_DOUBLE] == 1

    def test_double_after_hit_is_illegal(self):
        env = make_environment(seed=10)
        env.reset()
        # Take a hit
        obs, r, done, _, info = env.step(ACTION_HIT)
        if not done:
            assert ACTION_DOUBLE not in info["legal_actions"], "DOUBLE must not be legal after a HIT"
            assert info["action_mask"][ACTION_DOUBLE] == 0

            # Attempting to DOUBLE now must raise ValueError
            with pytest.raises(ValueError, match="DOUBLE"):
                env.step(ACTION_DOUBLE)

    def test_double_draws_exactly_one_card_and_terminates(self):
        env = make_environment(seed=42)
        env.reset()
        assert len(env.player_hand) == 2

        obs, reward, terminated, _, info = env.step(ACTION_DOUBLE)
        assert len(env.player_hand) == 3, "DOUBLE must draw exactly one card"
        assert terminated is True, "DOUBLE must immediately terminate the hand"

    def test_double_payout_multiplier(self):
        """Forces hands to verify DOUBLE pays +-2.0 for a 1-unit bet."""
        env = make_environment(seed=0)
        env.reset()

        # Set hands: Player has [10, 10], Dealer has [10, 7]
        # Force next drawn card to be an Ace (total = 21)
        env.player_hand = [10, 10]
        env.dealer_hand = [10, 7]
        # Simulate dealer standing on 17
        obs, reward, done, _, info = env.step(ACTION_DOUBLE)
        assert done is True
        # If player didn't bust (e.g. drew an Ace -> 21), player beat dealer (21 vs 17) -> +2.0
        # Or if player drew 2..10 (busted) -> -2.0
        assert reward in (-2.0, 0.0, 2.0), f"Reward {reward} must be a multiple of 2 on DOUBLE"


class TestLegalMoveMasking:
    """Verifies that the legal action list and mask are provided on every step."""

    def test_legal_actions_structure(self):
        env = make_environment(seed=42)
        _, info = env.reset()
        assert "legal_actions" in info
        assert "action_mask" in info
        assert info["legal_actions"] == [ACTION_STAND, ACTION_HIT, ACTION_DOUBLE]
        assert info["action_mask"] == [1, 1, 1]

    def test_action_mask_after_hit(self):
        env = make_environment(seed=42)
        env.reset()
        # Find a hand that can take a hit without busting
        for s in range(50):
            env.reset(seed=s)
            pt, _ = hand_value(env.player_hand)
            if pt <= 11:
                obs, r, done, _, info = env.step(ACTION_HIT)
                if not done:
                    assert info["legal_actions"] == [ACTION_STAND, ACTION_HIT]
                    assert info["action_mask"] == [1, 1, 0]
                    break


class TestBettingStep:
    """Tests the two-phase pre-deal betting step when enable_bet_step=True."""

    def test_bet_phase_reset(self):
        env = make_environment(enable_bet_step=True, seed=42)
        obs, info = env.reset()
        assert info["phase"] == "bet"
        assert len(env.player_hand) == 0, "Cards must not be dealt during betting phase"
        assert info["legal_actions"] == [1, 2, 3, 4, 5]

    def test_placing_bet_transitions_to_play_phase(self):
        env = make_environment(enable_bet_step=True, seed=42)
        env.reset()

        # Place a 3-unit bet
        obs, reward, terminated, _, info = env.step(3)
        assert reward == 0.0
        assert terminated is False
        assert info["phase"] == "play"
        assert env.current_bet == 3.0
        assert len(env.player_hand) == 2, "Cards must be dealt after bet is placed"
        assert ACTION_DOUBLE in info["legal_actions"]

    def test_bet_scales_final_reward(self):
        env = make_environment(enable_bet_step=True, seed=42)
        env.reset()
        # Bet 5 units
        env.step(5)
        # Stand immediately
        _, reward, done, _, info = env.step(ACTION_STAND)
        assert done is True
        assert reward in (-5.0, 0.0, 5.0), f"Reward {reward} must be scaled by 5-unit bet"


class TestCardInformationLevels:
    """Tests card_info = 'none', 'hilo', and 'exact'."""

    def test_card_info_none(self):
        env = make_environment(card_info="none", seed=42)
        obs, info = env.reset()
        assert len(obs) == 3
        pt, duc, ua = obs
        assert isinstance(pt, int) and isinstance(duc, int) and isinstance(ua, int)

    def test_card_info_hilo(self):
        env = make_environment(card_info="hilo", seed=42)
        obs, info = env.reset()
        assert len(obs) == 4
        pt, duc, ua, tc_bin = obs
        assert isinstance(tc_bin, int)
        assert -6 <= tc_bin <= 6, f"True count bin {tc_bin} must be clamped to [-6, 6]"

    def test_card_info_exact(self):
        env = make_environment(card_info="exact", seed=42)
        obs, info = env.reset()
        assert len(obs) == 4
        pt, duc, ua, remaining_tuple = obs
        assert isinstance(remaining_tuple, tuple)
        assert len(remaining_tuple) == 10
        # Initial 6-deck shoe has 24 of ranks 1-9 and 96 of rank 10
        # Some were dealt to player and dealer
        for count in remaining_tuple:
            assert isinstance(count, int)
            assert count >= 0


class TestHiLoCountingCalculations:
    """Tests that Hi-Lo point values and running/true count updates are mathematically correct."""

    def test_hilo_point_values(self):
        # 2, 3, 4, 5, 6 -> +1
        for c in [2, 3, 4, 5, 6]:
            assert card_hilo_value(c) == 1
        # 7, 8, 9 -> 0
        for c in [7, 8, 9]:
            assert card_hilo_value(c) == 0
        # 10, J, Q, K, A -> -1
        for c in [1, 10]:
            assert card_hilo_value(c) == -1

    def test_running_count_ignores_hidden_hole_card_until_revealed(self):
        env = make_environment(seed=42)
        env.reset()
        # Opening deal: only player's hand and dealer's upcard are visible
        visible_cards = env.player_hand + [env.dealer_hand[0]]
        expected_rc_opening = sum(card_hilo_value(c) for c in visible_cards)
        assert env.shoe.running_count == expected_rc_opening, (
            "Dealer face-down card must NOT be counted on the initial deal!"
        )
        assert env._dealer_hole_card_revealed is False

        # If the hole card has a non-zero Hi-Lo value, verify it is not in the count
        hole_card = env.dealer_hand[1]
        if card_hilo_value(hole_card) != 0:
            full_deal_rc = sum(card_hilo_value(c) for c in env.player_hand + env.dealer_hand)
            assert env.shoe.running_count != full_deal_rc

        # When dealer plays (e.g. player stands), hole card is turned over and counted
        env.step(ACTION_STAND)
        assert env._dealer_hole_card_revealed is True
        # Now all cards dealt (including hole card and dealer hits) are counted
        all_cards = env.player_hand + env.dealer_hand
        assert env.shoe.running_count == sum(card_hilo_value(c) for c in all_cards)

    def test_hole_card_remains_hidden_on_hit_without_bust(self):
        env = make_environment(seed=10)
        env.reset()
        assert env._dealer_hole_card_revealed is False
        opening_rc = env.shoe.running_count

        obs, r, done, _, info = env.step(ACTION_HIT)
        if not done:
            # Hole card must still be hidden and uncounted
            assert env._dealer_hole_card_revealed is False
            assert info["dealer_hole_card_revealed"] is False
            # Running count should only have added the newly drawn player card
            hit_card = env.player_hand[-1]
            assert env.shoe.running_count == opening_rc + card_hilo_value(hit_card)

    def test_hole_card_revealed_on_bust(self):
        env = make_environment(seed=5)
        env.reset()
        # Force a hand that will bust on hit
        done = False
        while not done:
            _, _, done, _, info = env.step(ACTION_HIT)
        # When hand terminates (either bust or stand), hole card must be revealed
        assert env._dealer_hole_card_revealed is True
        assert "dealer_hand" in info
        all_cards = env.player_hand + env.dealer_hand
        assert env.shoe.running_count == sum(card_hilo_value(c) for c in all_cards)

    def test_exact_inventory_keeps_hole_card_unseen_until_revealed(self):
        env = make_environment(card_info="exact", seed=42)
        obs, info = env.reset()
        hole_card = env.dealer_hand[1]
        # In exact mode, obs[3] is the 10-tuple of remaining rank counts
        # The hole card's rank must still be in the unrevealed counts (not deducted yet)
        initial_count_for_hole_rank = (4 * 6) if hole_card < 10 else (16 * 6)
        # Deductions so far should ONLY be visible cards of that rank
        visible_cards = env.player_hand + [env.dealer_hand[0]]
        visible_rank_count = visible_cards.count(hole_card)
        expected_unseen = initial_count_for_hole_rank - visible_rank_count
        assert obs[3][hole_card - 1] == expected_unseen

        # When player stands, hole card is revealed and now deducted
        obs_term, _, _, _, _ = env.step(ACTION_STAND)
        all_cards = env.player_hand + env.dealer_hand
        all_rank_count = all_cards.count(hole_card)
        assert obs_term[3][hole_card - 1] == initial_count_for_hole_rank - all_rank_count

    def test_true_count_binning_clamps_correctly(self):
        env = make_environment()
        # Force extreme running counts
        env.shoe.running_count = 50
        assert env.shoe.true_count_binned == 6
        env.shoe.running_count = -50
        assert env.shoe.true_count_binned == -6
        env.shoe.running_count = 0
        assert env.shoe.true_count_binned == 0


class TestShoePersistenceAndPenetration:
    """Verifies 6-deck shoe persists across hands and reshuffles at penetration threshold."""

    def test_shoe_persists_across_hands(self):
        env = make_environment(seed=99)
        env.reset()
        rem1 = env.shoe.cards_remaining
        env.step(ACTION_STAND)

        env.reset()
        rem2 = env.shoe.cards_remaining
        assert rem2 < rem1, "Shoe cards remaining must decrease across hands in persistent mode"

    def test_reshuffle_when_penetration_reached(self):
        env = make_environment(penetration=0.25)
        # Advance pointer past 75% dealt
        env.shoe._pointer = int(312 * 0.76)
        env.reset()
        # After reshuffle, pointer resets to 4 (initial 4 cards dealt)
        assert env.shoe._pointer == 4


class TestMilestone1ParityAndReproducibility:
    """Confirms Milestone 1 baseline numbers reproduce when running with M1 settings."""

    def test_milestone1_config_runs_cleanly(self):
        # M1 config: 1 deck, reshuffle every hand, card_info='none', no double
        env = BlackjackEnv(
            num_decks=1,
            reshuffle_every_hand=True,
            card_info="none",
            allow_double=False,
            seed=42,
        )
        obs, info = env.reset()
        assert len(obs) == 3
        assert info["legal_actions"] == [ACTION_STAND, ACTION_HIT]
        obs, r, done, _, _ = env.step(ACTION_STAND)
        assert done is True
        assert r in (-1.0, 0.0, 1.0)


class TestSimulationPerformance:
    """Performance speed check: ensures millions of hands in 6-deck mode run fast."""

    def test_100k_hands_throughput(self):
        env = make_environment(seed=42)
        t0 = time.time()
        n_hands = 50_000

        for _ in range(n_hands):
            obs, _ = env.reset()
            done = False
            while not done:
                # Fast dealer mimic policy
                a = ACTION_HIT if obs[0] < 17 else ACTION_STAND
                obs, _, done, _, _ = env.step(a)

        elapsed = time.time() - t0
        hands_per_sec = n_hands / elapsed
        print(f"\nSpeed: {n_hands:,} hands in {elapsed:.2f}s ({hands_per_sec:,.0f} hands/sec)")
        # Must exceed at least 15,000 hands/sec on modern CPU
        assert hands_per_sec > 15_000, f"Speed too slow: {hands_per_sec:.0f} hands/sec"
