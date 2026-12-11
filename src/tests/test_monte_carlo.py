import csv
from dataclasses import asdict
import json
import sys

import numpy as np
import pytest

from src.baseline_policies import basic_strategy_policy, dealer_mimic_policy, random_policy
from src.monte_carlo import (
    MonteCarloAgent, TrainingConfig, discounted_returns, generate_episode, train,
)
import src.monte_carlo.train_monte_carlo_m1 as training_cli


class ScriptedEnvironment:
    """Three-step hand that asserts the caller respects episode boundaries."""

    def __init__(self, *, terminal_truncated=False):
        self.seeds = []
        self.actions = []
        self.completed = 0
        self.position = None
        self.terminal_truncated = terminal_truncated

    def reset(self, *, seed=None):
        assert self.position in (None, 3), "reset before completing the hand"
        self.seeds.append(seed)
        self.position = 0
        return (12, 10, True), {}

    def step(self, action):
        assert self.position is not None and self.position < 3, "step after termination"
        self.actions.append(action)
        self.position += 1
        terminated = self.position == 3
        self.completed += int(terminated)
        states = [(13, 10, True), (17, 10, False), (17, 10, False)]
        return (
            states[self.position - 1], float(terminated), terminated,
            terminated and self.terminal_truncated, {},
        )


@pytest.mark.parametrize("terminal_truncated", [False, True])
def test_episode_records_all_rewards_and_stops_at_termination(terminal_truncated):
    env = ScriptedEnvironment(terminal_truncated=terminal_truncated)
    observed_states = []

    def policy(state, rng):
        observed_states.append(state)
        assert all(type(component) is int for component in state)
        return dealer_mimic_policy(state)

    episode = generate_episode(env, policy, np.random.default_rng(5), seed=91)
    assert episode == [
        ((12, 10, 1), 1, 0.0),
        ((13, 10, 1), 1, 0.0),
        ((17, 10, 0), 0, 1.0),
    ]
    assert observed_states == [step[0] for step in episode]
    assert env.actions == [1, 1, 0]
    assert env.seeds == [91]
    assert env.completed == 1


def test_q_values_are_means_of_observed_complete_returns():
    state, following = (12, 10, 1), (17, 10, 0)
    agent = MonteCarloAgent(gamma=0.5)
    for reward in (1.0, -1.0, 0.0, 1.0):
        agent.update([(state, 1, 0.0), (following, 0, reward)])
    assert agent.q_table[12, 10, 1, 1] == pytest.approx(0.125)
    assert agent.q_table[17, 10, 0, 0] == pytest.approx(0.25)
    assert agent.visit_counts[12, 10, 1, 1] == 4
    assert agent.visit_counts[17, 10, 0, 0] == 4
    assert np.count_nonzero(agent.visit_counts) == 2
    assert np.count_nonzero(agent.q_table) == 2


@pytest.mark.parametrize("greedy_action", [0, 1])
@pytest.mark.parametrize("epsilon", [0.0, 0.2, 1.0])
def test_epsilon_greedy_action_probabilities(greedy_action, epsilon):
    agent = MonteCarloAgent(epsilon=epsilon)
    agent.q_table[16, 10, 0, greedy_action] = 1.0
    rng = np.random.default_rng(841)
    actions = [agent.epsilon_greedy_policy((16, 10, 0), rng) for _ in range(20_000)]
    assert set(actions) <= {0, 1}
    greedy_rate = np.mean(np.array(actions) == greedy_action)
    assert greedy_rate == pytest.approx(1 - epsilon / 2, abs=0.015)
    if epsilon == 0:
        assert set(actions) == {greedy_action}


@pytest.mark.parametrize("episodes, log_every", [(1, 10), (7, 3), (9, 3)])
def test_training_completes_exact_episode_count_and_updates_every_hand(episodes, log_every):
    env = ScriptedEnvironment()
    config = TrainingConfig(episodes=episodes, epsilon=0.2, gamma=0.5, seed=37, log_every=log_every)
    agent, history = train(env, config)
    assert env.completed == episodes
    assert len(env.actions) == 3 * episodes
    assert env.seeds == [37] + [None] * (episodes - 1)
    assert history[-1]["episode"] == episodes
    assert sum(row["block_episodes"] for row in history) == episodes
    assert agent.visit_counts.sum() == 3 * episodes
    assert agent.visit_counts[12, 10, 1].sum() == episodes
    assert agent.visit_counts[13, 10, 1].sum() == episodes
    assert agent.visit_counts[17, 10, 0].sum() == episodes
    for state, expected_return in [((12, 10, 1), 0.25), ((13, 10, 1), 0.5), ((17, 10, 0), 1.0)]:
        visited = agent.visit_counts[state] > 0
        np.testing.assert_allclose(agent.q_table[state][visited], expected_return)


def direct_simulator_counts(policy, episodes, seed):
    """Replay hands without using generate_episode or preliminary_results."""
    from src.simulator import BlackjackEnv

    env = BlackjackEnv(
        num_decks=1, reshuffle_every_hand=True, infinite_deck=False,
        sab=True, natural=False,
    )
    rng = np.random.default_rng(seed)
    rewards = []
    try:
        for index in range(episodes):
            state, _ = env.reset(seed=seed if index == 0 else None)
            total = 0.0
            while True:
                action = policy(state, rng)
                assert env.action_space.contains(action)
                state, reward, terminated, truncated, _ = env.step(action)
                total += reward
                assert not truncated
                if terminated:
                    break
            rewards.append(total)
    finally:
        env.close()
    return {
        "wins": sum(reward > 0 for reward in rewards),
        "losses": sum(reward < 0 for reward in rewards),
        "ties": sum(reward == 0 for reward in rewards),
        "average_reward": sum(rewards) / episodes,
    }


def test_cli_trains_saves_and_reports_actual_simulator_outcomes(tmp_path, monkeypatch):
    output = tmp_path / "trained"
    arguments = [
        "train.py", "--episodes", "73", "--epsilon", "0.3", "--gamma", "0.9",
        "--seed", "11", "--log-every", "20", "--eval-episodes", "101",
        "--eval-seed", "25", "--output-dir", str(output),
    ]
    monkeypatch.setattr(sys, "argv", arguments)
    training_cli.main()

    agent, metadata = MonteCarloAgent.load(output / "monte_carlo.npz")
    assert metadata["training"] == asdict(TrainingConfig(73, 0.3, 0.9, 11, 20))
    assert agent.epsilon == 0.3 and agent.gamma == 0.9
    assert metadata["environment"] == {
        "class": "BlackjackEnv", "num_decks": 1, "reshuffle_every_hand": True,
        "infinite_deck": False, "natural": False, "sab": True, "dealer": "S17",
    }
    assert metadata == json.loads((output / "training_config.json").read_text())
    with (output / "training_history.csv").open(newline="") as source:
        history = list(csv.DictReader(source))
    assert [int(row["episode"]) for row in history] == [20, 40, 60, 73]
    assert sum(int(row["block_episodes"]) for row in history) == 73

    report = json.loads((output / "preliminary_results.json").read_text())
    assert report["evaluation"]["mc_epsilon"] == 0
    assert report["training_metadata"] == metadata
    q_before, counts_before = agent.q_table.copy(), agent.visit_counts.copy()
    policies = {
        "random": random_policy, "dealer_mimic": dealer_mimic_policy,
        "basic_strategy": basic_strategy_policy, "monte_carlo": agent.greedy_policy,
    }
    for name, policy in policies.items():
        actual = direct_simulator_counts(policy, 101, 25)
        recorded = report["policies"][name]
        assert recorded["episodes"] == 101
        assert recorded["seed"] == 25
        for field, value in actual.items():
            assert recorded[field] == value
        for count, rate in [("wins", "win_rate"), ("losses", "loss_rate"), ("ties", "tie_rate")]:
            assert recorded[rate] == actual[count] / 101
    np.testing.assert_array_equal(agent.q_table, q_before)
    np.testing.assert_array_equal(agent.visit_counts, counts_before)

    def unexpected_training(*args, **kwargs):
        pytest.fail("evaluate-only must not train")

    monkeypatch.setattr(training_cli, "train", unexpected_training)
    recheck = tmp_path / "rechecked"
    arguments = [
        "train.py", "--evaluate-only", str(output / "monte_carlo.npz"),
        "--eval-episodes", "101", "--eval-seed", "25", "--output-dir", str(recheck),
    ]
    monkeypatch.setattr(sys, "argv", arguments)
    training_cli.main()
    assert json.loads((recheck / "preliminary_results.json").read_text()) == report
    assert not (recheck / "training_history.csv").exists()


def test_returns_and_first_visit_pair_updates():
    state, other = (15, 10, 0), (16, 10, 0)
    episode = [(state, 1, 1.0), (other, 1, 2.0), (state, 1, 4.0), (state, 0, 8.0)]
    assert discounted_returns(episode, 0.5) == [4.0, 6.0, 8.0, 8.0]
    agent = MonteCarloAgent(gamma=0.5)
    agent.update(episode)
    assert agent.visit_counts[15, 10, 0, 1] == 1
    assert agent.q_table[15, 10, 0, 1] == 4.0
    assert agent.q_table[15, 10, 0, 0] == 8.0
    agent.update([(state, 1, -1.0)])
    assert agent.visit_counts[15, 10, 0, 1] == 2
    assert agent.q_table[15, 10, 0, 1] == 1.5


def test_policy_improvement_and_tie_breaking():
    state = (15, 10, 0)
    agent = MonteCarloAgent(epsilon=0)
    rng = np.random.default_rng(42)
    assert agent.greedy_policy(state) == 0
    agent.update([(state, 1, 1.0)])
    assert agent.epsilon_greedy_policy(state, rng) == 1
    agent.q_table[15, 10, 0, 0] = 1.0
    assert agent.greedy_policy(state) == 0


def test_boolean_usable_ace_indexes_as_integer():
    agent = MonteCarloAgent()
    agent.update([((18, 10, True), 1, 1.0)])
    assert agent.q_table[18, 10, 1, 1] == 1.0
    assert agent.greedy_policy((18, 10, True)) == 1
    assert agent.greedy_policy((18, 10, False)) == 0


@pytest.mark.parametrize("gamma, expected", [(0, [0, 1]), (1, [1, 1])])
def test_discount_endpoints(gamma, expected):
    assert discounted_returns([((15, 10, 0), 1, 0), ((18, 10, 0), 0, 1)], gamma) == expected


class TruncatedEnvironment:
    def reset(self, *, seed=None):
        return (15, 10, 0), {}

    def step(self, action):
        return (16, 10, 0), 0.0, False, True, {}


def test_truncated_episode_rejected():
    with pytest.raises(RuntimeError, match="truncated"):
        generate_episode(TruncatedEnvironment(), dealer_mimic_policy, np.random.default_rng(1))


@pytest.mark.parametrize("settings", [
    {"episodes": 0}, {"epsilon": -0.1}, {"epsilon": 1.1},
    {"gamma": -1}, {"gamma": float("nan")}, {"seed": -1}, {"log_every": 0},
])
def test_invalid_training_settings(settings):
    with pytest.raises(ValueError):
        TrainingConfig(**settings)


def test_training_reproducibility_and_saved_agent(tmp_path):
    config = TrainingConfig(episodes=1000, seed=9, log_every=300)
    first_env, second_env = training_cli.make_environment(), training_cli.make_environment()
    try:
        first, history = train(first_env, config)
        second, second_history = train(second_env, config)
    finally:
        first_env.close()
        second_env.close()
    np.testing.assert_array_equal(first.q_table, second.q_table)
    np.testing.assert_array_equal(first.visit_counts, second.visit_counts)
    assert history == second_history
    assert [row["block_episodes"] for row in history] == [300, 300, 300, 100]
    assert np.count_nonzero(first.visit_counts) > 100
    path = tmp_path / "agent.npz"
    first.save(path, {"training_seed": 9})
    loaded, metadata = MonteCarloAgent.load(path)
    np.testing.assert_array_equal(loaded.q_table, first.q_table)
    np.testing.assert_array_equal(loaded.visit_counts, first.visit_counts)
    assert (loaded.epsilon, loaded.gamma) == (config.epsilon, config.gamma)
    assert metadata == {"training_seed": 9}
    for total in range(4, 22):
        assert loaded.greedy_policy((total, 10, 0)) == first.greedy_policy((total, 10, 0))


def test_default_environment_uses_custom_single_deck_and_sab_rules():
    from src.simulator import BlackjackEnv

    env = training_cli.make_environment()
    try:
        assert isinstance(env, BlackjackEnv)
        assert env.sab is True and env.natural is False
        assert env.num_decks == 1 and env.infinite_deck is False
        assert env.reshuffle_every_hand is True
        env.reset(seed=42)
        assert env.shoe.cards_total == 52
        assert env.shoe.cards_remaining == 48
        env.step(0)
        env.reset()
        assert env.shoe.cards_remaining == 48
        # SAB: a player natural beats the dealer's three-card 21.
        env.player_hand = [1, 10]
        env.dealer_hand = [7, 7, 7]
        _, reward, terminated, _, _ = env.step(0)
        assert terminated and reward == 1.0
    finally:
        env.close()


@pytest.mark.parametrize("environment", [
    {"id": "Blackjack-v1", "natural": False, "sab": False},
    {**training_cli.environment_settings(), "sab": False},
    {**training_cli.environment_settings(), "infinite_deck": True},
    {**training_cli.environment_settings(), "num_decks": 6},
    {**training_cli.environment_settings(), "reshuffle_every_hand": False},
    {},
])
def test_evaluate_only_rejects_incompatible_checkpoint(tmp_path, monkeypatch, capsys, environment):
    path = tmp_path / "old.npz"
    MonteCarloAgent().save(path, {"environment": environment})
    monkeypatch.setattr(sys, "argv", ["train.py", "--evaluate-only", str(path)])
    with pytest.raises(SystemExit) as error:
        training_cli.main()
    assert error.value.code == 2
    assert "Retrain" in capsys.readouterr().err
