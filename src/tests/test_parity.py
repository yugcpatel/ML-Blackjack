"""
src/tests/test_parity.py
========================
Tests verifying statistical and API parity between custom BlackjackEnv
and official Gymnasium Blackjack-v1 (sab=True, natural=False).
"""

import pytest
import numpy as np
import gymnasium as gym
from src.simulator.env import BlackjackEnv
from src.policies.baselines import dealer_mimic_policy


class TestGymnasiumParity:
    def test_gym_env_matches_custom_obs_shape(self):
        gym_env = gym.make("Blackjack-v1", natural=False, sab=True).unwrapped
        custom_env = BlackjackEnv(infinite_deck=True, sab=True)

        obs_g, _ = gym_env.reset(seed=42)
        obs_c, _ = custom_env.reset(seed=42)

        assert len(obs_g) == 3 and len(obs_c) == 3
        assert isinstance(obs_c[0], int)
        assert isinstance(obs_c[1], int)
        assert isinstance(obs_c[2], int)
        gym_env.close()

    def test_reward_distribution_within_tolerance(self):
        """10,000 hand dealer-mimic comparison between Gymnasium and Custom infinite deck."""
        N = 10_000
        gym_env = gym.make("Blackjack-v1", natural=False, sab=True).unwrapped
        custom_env = BlackjackEnv(infinite_deck=True, sab=True)

        gym_env.reset(seed=42)
        custom_env.reset(seed=42)

        def run(env):
            rewards = []
            for _ in range(N):
                obs, _ = env.reset()
                done = False
                while not done:
                    action = dealer_mimic_policy(obs)
                    obs, r, term, trunc, _ = env.step(action)
                    done = term or trunc
                rewards.append(r)
            return float(np.mean(rewards))

        gym_mean = run(gym_env)
        custom_mean = run(custom_env)

        assert abs(custom_mean - gym_mean) < 0.04, (
            f"Parity mismatch: Custom {custom_mean:.4f} vs Gym {gym_mean:.4f}"
        )

