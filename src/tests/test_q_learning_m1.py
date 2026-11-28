import csv
import json
import sys

import numpy as np
import pytest

from src.q_learning.q_learning_m1 import QLearningAgent, QLearningConfig, train
from src.simulator import BlackjackEnv
import src.q_learning.train_q_learning_m1 as cli


class FakeGame:
    """A pretend game: every hand lasts exactly 3 steps and ends with reward +1."""

    def __init__(self):
        self.actions = []
        self.seeds = []
        self.completed = 0
        self.step_number = None

    def reset(self, *, seed=None):
        self.seeds.append(seed)
        self.step_number = 0
        return (12, 10, True), {}

    def step(self, action):
        self.actions.append(action)
        self.step_number += 1
        done = self.step_number == 3
        self.completed += int(done)
        states = [(13, 10, True), (17, 10, False), (17, 10, False)]
        reward = 1.0 if done else 0.0
        return states[self.step_number - 1], reward, done, False, {}


# Table and the update
def test_table_starts_empty():
    agent = QLearningAgent()
    assert agent.q_table.shape == (32, 11, 2, 2)
    assert not agent.q_table.any()

def test_update_when_hand_ends_uses_only_the_reward():
    agent = QLearningAgent(alpha=0.1, gamma=1.0)
    agent.update((15, 10, 0), 1, 1.0, (0, 0, 0), True)
    assert agent.q_table[15, 10, 0, 1] == pytest.approx(0.1)
    assert np.count_nonzero(agent.q_table) == 1

def test_update_mid_hand_looks_at_best_next_score():
    agent = QLearningAgent(alpha=0.5, gamma=0.9)
    agent.q_table[17, 10, 0, 0] = 0.5
    agent.q_table[17, 10, 0, 1] = 0.2
    agent.update((13, 10, 0), 1, 0.0, (17, 10, 0), False)
    assert agent.q_table[13, 10, 0, 1] == pytest.approx(0.225)

# Learning flows backward
@pytest.mark.parametrize("episodes, expected", [
    (1, (0.0, 0.0, 1.0)),
    (2, (0.0, 1.0, 1.0)),
    (3, (1.0, 1.0, 1.0)),
])
def test_value_flows_backward_one_step_per_hand(episodes, expected):
    env = FakeGame()
    config = QLearningConfig(episodes=episodes, alpha=1.0, epsilon=0.0,
                            gamma=1.0, seed=7, log_every=10)
    agent, history = train(env, config)
    first, middle, last = expected
    assert agent.q_table[12, 10, 1, 0] == pytest.approx(first)
    assert agent.q_table[13, 10, 1, 0] == pytest.approx(middle)
    assert agent.q_table[17, 10, 0, 0] == pytest.approx(last)

# Choosing moves 
def test_greedy_policy_picks_the_higher_score_and_stands_on_ties():
    agent = QLearningAgent()
    state = (15, 10, 0)
    assert agent.greedy_policy(state) == 0      # tie, so stand
    agent.q_table[15, 10, 0, 1] = 0.3
    assert agent.greedy_policy(state) == 1      # hit is better
    agent.q_table[15, 10, 0, 0] = 0.5
    assert agent.greedy_policy(state) == 0      # stand is better

def test_true_usable_ace_works_as_index():
    agent = QLearningAgent(alpha=1.0)
    agent.update((18, 10, True), 1, 1.0, (0, 0, 0), True)
    assert agent.q_table[18, 10, 1, 1] == 1.0
    assert agent.greedy_policy((18, 10, True)) == 1
    assert agent.greedy_policy((18, 10, False)) == 0

@pytest.mark.parametrize("greedy_action", [0, 1])
@pytest.mark.parametrize("epsilon", [0.0, 0.2, 1.0])
def test_random_move_rate_matches_epsilon(greedy_action, epsilon):
    agent = QLearningAgent(epsilon=epsilon)
    agent.q_table[16, 10, 0, greedy_action] = 1.0
    rng = np.random.default_rng(841)
    actions = [agent.epsilon_greedy_policy((16, 10, 0), rng) for _ in range(20_000)]
    rate = np.mean(np.array(actions) == greedy_action)
    assert rate == pytest.approx(1 - epsilon / 2, abs=0.015)

# Training 
def test_training_plays_the_right_number_of_hands():
    env = FakeGame()
    config = QLearningConfig(episodes=7, epsilon=0.2, seed=37, log_every=3)
    agent, history = train(env, config)
    assert env.completed == 7
    assert len(env.actions) == 21                  # 3 steps per hand
    assert env.seeds == [37] + [None] * 6          # only the first hand is seeded
    assert history[-1]["episode"] == 7
    assert sum(row["block_episodes"] for row in history) == 7


def test_same_seed_gives_the_same_table():
    config = QLearningConfig(episodes=1000, seed=9, log_every=300)
    results = []
    for _ in range(2):
        env = BlackjackEnv(sab=False)
        results.append(train(env, config))
        env.close()
    (first, history_a), (second, history_b) = results
    np.testing.assert_array_equal(first.q_table, second.q_table)
    assert history_a == history_b
    assert np.count_nonzero(first.q_table) > 50

# Saving and loading
def test_save_and_load_keep_everything(tmp_path):
    agent = QLearningAgent(alpha=0.02, epsilon=0.3, gamma=0.9)
    agent.q_table = np.random.default_rng(1).normal(size=agent.q_table.shape)
    path = tmp_path / "agent.npz"
    agent.save(path, {"note": "hello"})

    loaded, metadata = QLearningAgent.load(path)
    np.testing.assert_array_equal(loaded.q_table, agent.q_table)
    assert (loaded.alpha, loaded.epsilon, loaded.gamma) == (0.02, 0.3, 0.9)
    assert metadata == {"note": "hello"}

# Testing agent doesn't change during evaluation
def test_evaluate_counts_wins_losses_and_ties():
    result = cli.evaluate(FakeGame(), lambda state, rng: 0, episodes=5, seed=3)
    assert result["wins"] == 5
    assert result["losses"] == 0
    assert result["ties"] == 0
    assert result["average_reward"] == 1.0


def test_evaluate_does_not_change_the_agent():
    agent = QLearningAgent()
    agent.q_table = np.random.default_rng(2).normal(size=agent.q_table.shape)
    before = agent.q_table.copy()
    env = cli.make_environment()
    result = cli.evaluate(env, agent.greedy_policy, episodes=200, seed=5)
    env.close()
    np.testing.assert_array_equal(agent.q_table, before)
    total = result["win_rate"] + result["loss_rate"] + result["tie_rate"]
    assert total == pytest.approx(1.0)

# Ensure single deck environment 
def test_environment_is_single_deck_reshuffled_every_hand():
    env = cli.make_environment()
    assert isinstance(env, BlackjackEnv)
    assert env.num_decks == 1
    assert env.reshuffle_every_hand is True
    assert env.infinite_deck is False
    env.reset()
    assert env.shoe.cards_total == 52
    assert env.shoe.cards_remaining == 48          # 4 cards were just dealt
    env.close()
    assert cli.make_environment(sab=True).sab is True

# The whole command-line script
@pytest.mark.parametrize("sab", [False, True])
def test_command_line_run_saves_everything(tmp_path, monkeypatch, sab):
    output = tmp_path / "run"
    args = [
        "train_q_learning.py", "--episodes", "50", "--alpha", "0.02",
        "--epsilon", "0.3", "--gamma", "0.9", "--seed", "11",
        "--log-every", "20", "--eval-episodes", "30", "--eval-seed", "25",
        "--output-dir", str(output),
    ]
    if not sab:
        args.append("--no-sab")
    monkeypatch.setattr(sys, "argv", args)
    cli.main()

    agent, metadata = QLearningAgent.load(output / "q_learning.npz")
    assert (agent.alpha, agent.epsilon, agent.gamma) == (0.02, 0.3, 0.9)
    assert metadata["environment"]["sab"] is sab
    assert metadata["environment"]["num_decks"] == 1
    assert metadata["environment"]["infinite_deck"] is False
    assert metadata == json.loads((output / "q_learning_training_config.json").read_text())

    with (output / "q_learning_training_history.csv").open(newline="") as source:
        history = list(csv.DictReader(source))
    assert [int(row["episode"]) for row in history] == [20, 40, 50]
    assert sum(int(row["block_episodes"]) for row in history) == 50

    report = json.loads((output / "q_learning_preliminary_results.json").read_text())
    assert report["evaluation"]["q_epsilon"] == 0
    assert set(report["policies"]) == {"random", "dealer_mimic", "basic_strategy", "q_learning"}
    for row in report["policies"].values():
        assert row["episodes"] == 30