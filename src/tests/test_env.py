"""
src/tests/test_env.py
=====================
Unit tests for BlackjackEnv Gymnasium API compliance, observation ranges,
step/reset behavior, player busts, and usable ace transitions.
"""

import pytest
from src.simulator.rules import hand_value


class TestGymnasiumAPIContract:
    def test_reset_returns_tuple_obs_info(self, env_default):
        res = env_default.reset(seed=42)
        assert isinstance(res, tuple) and len(res) == 2
        obs, info = res
        assert isinstance(obs, tuple) and len(obs) == 3
        assert isinstance(info, dict)

    def test_obs_types_are_int(self, env_default):
        obs, _ = env_default.reset(seed=42)
        pt, duc, ua = obs
        assert isinstance(pt, int)
        assert isinstance(duc, int)
        assert isinstance(ua, int)

    def test_usable_ace_is_0_or_1(self, env_default):
        for s in range(50):
            obs, _ = env_default.reset(seed=s)
            assert obs[2] in (0, 1)

    def test_step_returns_5_tuple(self, env_default):
        env_default.reset(seed=42)
        res = env_default.step(0)  # STAND
        assert isinstance(res, tuple) and len(res) == 5
        obs, reward, terminated, truncated, info = res
        assert isinstance(obs, tuple) and len(obs) == 3
        assert isinstance(reward, float)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert isinstance(info, dict)

    def test_truncated_always_false(self, env_default):
        for s in range(25):
            env_default.reset(seed=s)
            _, _, _, truncated, _ = env_default.step(0)
            assert truncated is False

    def test_invalid_action_raises(self, env_default):
        env_default.reset(seed=0)
        with pytest.raises(ValueError):
            env_default.step(2)

    def test_info_has_required_keys_on_reset(self, env_default):
        _, info = env_default.reset(seed=0)
        assert "player_hand" in info
        assert "dealer_upcard" in info

    def test_info_has_required_keys_on_stand(self, env_default):
        env_default.reset(seed=0)
        _, _, _, _, info = env_default.step(0)
        assert "player_hand" in info
        assert "dealer_hand" in info
        assert "dealer_total" in info
        assert "outcome" in info

    def test_reward_values(self, env_default):
        valid = {-1.0, 0.0, 1.0}
        for s in range(50):
            env_default.reset(seed=s)
            done = False
            while not done:
                _, r, done, _, _ = env_default.step(s % 2)
            assert r in valid


class TestObservationRanges:
    def test_player_total_range_on_reset(self, env_default):
        for s in range(100):
            obs, _ = env_default.reset(seed=s)
            assert 4 <= obs[0] <= 21

    def test_dealer_upcard_range(self, env_default):
        for s in range(100):
            obs, _ = env_default.reset(seed=s)
            assert 1 <= obs[1] <= 10


class TestPlayerBust:
    def test_bust_gives_negative_reward_and_immediate_termination(self, env_default):
        found_bust = False
        for s in range(500):
            env_default.reset(seed=s)
            done = False
            while not done:
                obs, reward, done, _, info = env_default.step(1)  # HIT
                if done and reward == -1.0:
                    assert obs[0] > 21
                    assert len(env_default.dealer_hand) == 2, "Dealer should not draw if player busts"
                    found_bust = True
                    break
            if found_bust:
                break
        assert found_bust


class TestUsableAceTransitions:
    def test_ace_converts_from_11_to_1(self, env_infinite):
        # Manually verify hand with Ace converting
        env_infinite.reset(seed=0)
        env_infinite.player_hand = [1, 4]  # soft 15, usable_ace = 1
        assert hand_value(env_infinite.player_hand) == (15, True)

        # Draw 10 -> [1, 4, 10] -> 15 (hard, usable_ace = 0)
        env_infinite.player_hand.append(10)
        assert hand_value(env_infinite.player_hand) == (15, False)


class TestEpisodeFlow:
    def test_multiple_hits_then_stand(self, env_default):
        env_default.reset(seed=42)
        obs, r, done, _, _ = env_default.step(1)
        if not done:
            obs, r, done, _, _ = env_default.step(0)
        assert done is True
        assert r in (-1.0, 0.0, 1.0)

    def test_stand_on_deal(self, env_default):
        env_default.reset(seed=42)
        _, r, done, _, info = env_default.step(0)
        assert done is True
        assert r in (-1.0, 0.0, 1.0)
        assert info["dealer_total"] >= 17 or info["dealer_total"] > 21

