import csv
import json
import sys

import numpy as np
import pytest

from src.baseline_policies import dealer_mimic_policy
from src.q_learning.q_learning_m2 import (
    DOUBLE, HIT, STAND, QLearningAgentM2, QLearningConfigM2, TABLE_SHAPE, to_state, train,
)
from src.simulator import make_environment
import src.q_learning.train_q_learning_m2 as cli


class FakeGame:
    """A pretend game: every hand lasts exactly 3 steps and ends with reward +1.
    DOUBLE is only legal on the first step, like the real game."""

    card_info = "none"

    def __init__(self):
        self.actions = []
        self.seeds = []
        self.completed = 0
        self.step_number = None

    def _legal(self):
        return [0, 1, 2] if self.step_number == 0 else [0, 1]

    def reset(self, *, seed=None):
        self.seeds.append(seed)
        self.step_number = 0
        return (12, 10, True), {"legal_actions": self._legal()}

    def step(self, action):
        if action not in self._legal():
            raise ValueError(f"illegal move {action}")
        self.actions.append(action)
        self.step_number += 1
        done = self.step_number == 3
        self.completed += int(done)
        states = [(13, 10, True), (17, 10, False), (17, 10, False)]
        reward = 1.0 if done else 0.0
        return states[self.step_number - 1], reward, done, False, {"legal_actions": self._legal()}


# The table and the state
def test_table_has_three_moves_and_starts_empty():
    agent = QLearningAgentM2()
    assert TABLE_SHAPE == (32, 11, 2, 3)
    assert agent.q_table.shape == (32, 11, 2, 3)
    assert not agent.q_table.any()


def test_to_state_makes_plain_ints():
    state = to_state((12, 10, True))
    assert state == (12, 10, 1)
    assert all(type(x) is int for x in state)
    assert to_state((np.int64(12), np.int64(10), np.int64(0))) == (12, 10, 0)


# Choosing moves
def test_best_action_ignores_illegal_moves():
    agent = QLearningAgentM2()
    state = (15, 10, 0)
    agent.q_table[15, 10, 0] = [0.1, 0.3, 0.9]
    assert agent.best_action(state, [0, 1, 2]) == DOUBLE      # double is best and legal
    assert agent.best_action(state, [0, 1]) == 1              # double not legal: hit is best of the rest


def test_best_action_stands_on_ties():
    agent = QLearningAgentM2()
    assert agent.best_action((15, 10, 0), [0, 1, 2]) == 0
    agent.q_table[15, 10, 0, 1] = 0.3
    agent.q_table[15, 10, 0, 0] = 0.5
    assert agent.best_action((15, 10, 0), [0, 1, 2]) == 0


@pytest.mark.parametrize("legal", [[0, 1], [0, 1, 2]])
@pytest.mark.parametrize("greedy_action", [0, 1])
@pytest.mark.parametrize("epsilon", [0.0, 0.2, 1.0])
def test_random_moves_stay_legal_and_match_epsilon(legal, greedy_action, epsilon):
    agent = QLearningAgentM2(epsilon=epsilon)
    agent.q_table[16, 10, 0, greedy_action] = 1.0
    rng = np.random.default_rng(841)
    actions = [agent.choose_action((16, 10, 0), legal, rng) for _ in range(20_000)]
    assert set(actions) <= set(legal)
    rate = np.mean(np.array(actions) == greedy_action)
    assert rate == pytest.approx(1 - epsilon + epsilon / len(legal), abs=0.015)


# The update
def test_update_at_end_of_hand_uses_only_the_reward():
    agent = QLearningAgentM2(alpha=0.1, gamma=1.0)
    agent.update((15, 10, 0), DOUBLE, 2.0, (0, 0, 0), [0, 1], True)
    assert agent.q_table[15, 10, 0, DOUBLE] == pytest.approx(0.2)
    assert np.count_nonzero(agent.q_table) == 1


def test_update_mid_hand_only_looks_at_legal_next_moves():
    state, next_state = (13, 10, 0), (17, 10, 0)

    agent = QLearningAgentM2(alpha=0.5, gamma=0.9)
    agent.q_table[17, 10, 0] = [0.5, 0.2, 9.0]
    agent.update(state, 1, 0.0, next_state, [0, 1], False)         # double not legal next
    assert agent.q_table[13, 10, 0, 1] == pytest.approx(0.5 * 0.9 * 0.5)

    agent = QLearningAgentM2(alpha=0.5, gamma=0.9)
    agent.q_table[17, 10, 0] = [0.5, 0.2, 9.0]
    agent.update(state, 1, 0.0, next_state, [0, 1, 2], False)      # double legal next
    assert agent.q_table[13, 10, 0, 1] == pytest.approx(0.5 * 0.9 * 9.0)


@pytest.mark.parametrize("episodes, expected", [
    (1, (0.0, 0.0, 1.0)),
    (2, (0.0, 1.0, 1.0)),
    (3, (1.0, 1.0, 1.0)),
])
def test_value_flows_backward_one_step_per_hand(episodes, expected):
    env = FakeGame()
    config = QLearningConfigM2(episodes=episodes, alpha=1.0, epsilon=0.0,
                               gamma=1.0, seed=7, log_every=10)
    agent, history = train(env, config)
    first, middle, last = expected
    assert agent.q_table[12, 10, 1, 0] == pytest.approx(first)
    assert agent.q_table[13, 10, 1, 0] == pytest.approx(middle)
    assert agent.q_table[17, 10, 0, 0] == pytest.approx(last)


# Training
def test_training_plays_the_right_number_of_hands_and_counts_doubles():
    env = FakeGame()
    config = QLearningConfigM2(episodes=40, epsilon=0.5, seed=37, log_every=15)
    agent, history = train(env, config)
    assert env.completed == 40
    assert len(env.actions) == 120                       # 3 steps per hand
    assert env.seeds == [37] + [None] * 39               # only the first hand is seeded
    assert history[-1]["episode"] == 40
    assert sum(row["block_episodes"] for row in history) == 40
    logged_doubles = sum(row["double_rate"] * row["block_episodes"] for row in history)
    assert logged_doubles == pytest.approx(env.actions.count(DOUBLE))
    assert env.actions.count(DOUBLE) > 0                 # it did try doubling


def test_training_refuses_exact_card_information():
    env = FakeGame()
    env.card_info = "exact"
    with pytest.raises(ValueError):
        train(env, QLearningConfigM2(episodes=1))


def test_training_on_the_real_game_never_makes_an_illegal_move():
    # The real game raises an error on an illegal move, so finishing proves it.
    env = make_environment(card_info="none", seed=3)
    agent, history = train(env, QLearningConfigM2(episodes=3000, epsilon=0.3, seed=3, log_every=1000))
    env.close()
    assert agent.q_table[:, :, :, DOUBLE].any()          # it tried doubling
    assert len(history) == 3


def test_same_seed_gives_the_same_table():
    config = QLearningConfigM2(episodes=5000, seed=9, log_every=2000)
    results = []
    for _ in range(2):
        env = make_environment(card_info="none", seed=config.seed)
        results.append(train(env, config))
        env.close()
    (first, history_a), (second, history_b) = results
    np.testing.assert_array_equal(first.q_table, second.q_table)
    assert history_a == history_b
    assert np.count_nonzero(first.q_table) > 50


# Saving and loading
def test_save_and_load_keep_everything(tmp_path):
    agent = QLearningAgentM2(alpha=0.02, epsilon=0.3, gamma=0.9)
    agent.q_table = np.random.default_rng(1).normal(size=agent.q_table.shape)
    path = tmp_path / "agent.npz"
    agent.save(path, {"note": "hello"})

    loaded, metadata = QLearningAgentM2.load(path)
    np.testing.assert_array_equal(loaded.q_table, agent.q_table)
    assert (loaded.alpha, loaded.epsilon, loaded.gamma) == (0.02, 0.3, 0.9)
    assert loaded.card_info == "none"
    assert metadata == {"note": "hello"}


# Testing a player
def test_evaluate_counts_wins_losses_and_ties():
    stand = lambda state, legal, rng: 0
    result = cli.evaluate(FakeGame(), stand, episodes=5, seed=3)
    assert result["wins"] == 5
    assert result["losses"] == 0
    assert result["ties"] == 0
    assert result["average_reward"] == 1.0
    assert result["double_rate"] == 0.0
    assert result["ci95"] == 0.0


def test_evaluate_counts_doubles():
    double_when_legal = lambda state, legal, rng: 2 if 2 in legal else 0
    result = cli.evaluate(FakeGame(), double_when_legal, episodes=5, seed=3)
    assert result["double_rate"] == 1.0


def test_evaluate_does_not_change_the_agent():
    agent = QLearningAgentM2()
    agent.q_table = np.random.default_rng(2).normal(size=agent.q_table.shape)
    before = agent.q_table.copy()
    env = make_environment(card_info="none", seed=5)
    result = cli.evaluate(env, lambda s, legal, rng: agent.best_action(s, legal), episodes=200, seed=5)
    env.close()
    np.testing.assert_array_equal(agent.q_table, before)
    total = result["win_rate"] + result["loss_rate"] + result["tie_rate"]
    assert total == pytest.approx(1.0)
    assert 0.0 <= result["double_rate"] <= 1.0


def test_hit_stand_only_wrapper_passes_the_old_baselines_through():
    wrapped = cli.hit_stand_only(dealer_mimic_policy)
    rng = np.random.default_rng(0)
    assert wrapped((12, 10, 0), [0, 1, 2], rng) == 1
    assert wrapped((18, 10, 0), [0, 1], rng) == 0


# The game rules
def test_environment_is_the_shared_six_deck_game():
    env = make_environment(card_info="none")
    assert cli.describe_environment(env) == {
        "num_decks": 6,
        "reshuffle_every_hand": False,
        "penetration": 0.25,
        "sab": True,
        "natural": False,
        "card_info": "none",
        "allow_double": True,
        "enable_bet_step": False,
    }
    env.close()


# Hi-Lo card information
def test_hilo_table_has_a_count_dimension():
    agent = QLearningAgentM2(card_info="hilo")
    assert agent.q_table.shape == (32, 11, 2, 13, 3)
    assert not agent.q_table.any()
    with pytest.raises(ValueError):
        QLearningAgentM2(card_info="exact")


@pytest.mark.parametrize("count, position", [(-6, 0), (-1, 5), (0, 6), (3, 9), (6, 12)])
def test_to_state_shifts_the_count_to_a_table_position(count, position):
    assert to_state((12, 10, 1, count)) == (12, 10, 1, position)


@pytest.mark.parametrize("count", [-7, 7, 13])
def test_to_state_rejects_a_count_outside_the_expected_range(count):
    with pytest.raises(ValueError):
        to_state((12, 10, 1, count))


def test_update_and_best_action_keep_each_count_separate():
    agent = QLearningAgentM2(alpha=1.0, card_info="hilo")
    low, high = (12, 10, 0, 3), (12, 10, 0, 9)           # the same hand at two different counts
    agent.update(low, HIT, 1.0, (0, 0, 0, 0), [0, 1], True)
    agent.update(high, STAND, 1.0, (0, 0, 0, 0), [0, 1], True)
    assert agent.best_action(low, [0, 1]) == HIT
    assert agent.best_action(high, [0, 1]) == STAND
    assert np.count_nonzero(agent.q_table) == 2


def test_hilo_agent_saves_and_loads_with_its_card_info(tmp_path):
    agent = QLearningAgentM2(card_info="hilo")
    agent.q_table = np.random.default_rng(1).normal(size=agent.q_table.shape)
    agent.save(tmp_path / "hilo.npz", {"note": "hi-lo"})
    loaded, metadata = QLearningAgentM2.load(tmp_path / "hilo.npz")
    assert loaded.card_info == "hilo"
    assert loaded.q_table.shape == (32, 11, 2, 13, 3)
    np.testing.assert_array_equal(loaded.q_table, agent.q_table)


def test_training_on_the_real_hilo_game_uses_the_count():
    env = make_environment(card_info="hilo", seed=3)
    agent, history = train(env, QLearningConfigM2(episodes=3000, epsilon=0.3, seed=3, log_every=1000))
    env.close()
    assert agent.card_info == "hilo"
    counts_visited = agent.q_table.any(axis=(0, 1, 2, 4))      # one yes/no per count position
    assert counts_visited.sum() > 1


def test_hit_stand_only_wrapper_hides_the_count_from_the_old_baselines():
    seen = []
    wrapped = cli.hit_stand_only(lambda state, rng: seen.append(state) or 0)
    wrapped((12, 10, 0, 6), [0, 1], np.random.default_rng(0))
    assert seen == [(12, 10, 0)]


# The whole command-line script
def run_cli(monkeypatch, output, sab, card_info="none"):
    args = [
        "train_q_learning_m2.py", "--episodes", "60", "--alpha", "0.02",
        "--epsilon", "0.3", "--gamma", "0.9", "--seed", "11",
        "--log-every", "20", "--eval-episodes", "30", "--eval-seed", "25",
        "--card-info", card_info, "--output-dir", str(output),
    ]
    if not sab:
        args.append("--no-sab")
    monkeypatch.setattr(sys, "argv", args)
    cli.main()


@pytest.mark.parametrize("sab", [True, False])
def test_command_line_run_saves_everything_and_is_repeatable(tmp_path, monkeypatch, sab):
    output = tmp_path / "run"
    run_cli(monkeypatch, output, sab)

    agent, metadata = QLearningAgentM2.load(output / "q_learning_m2.npz")
    assert (agent.alpha, agent.epsilon, agent.gamma) == (0.02, 0.3, 0.9)
    assert metadata["environment"]["sab"] is sab
    assert metadata["environment"]["num_decks"] == 6
    assert metadata["environment"]["card_info"] == "none"
    assert metadata["environment"]["allow_double"] is True
    assert metadata == json.loads((output / "q_learning_m2_training_config.json").read_text())

    with (output / "q_learning_m2_training_history.csv").open(newline="") as source:
        history = list(csv.DictReader(source))
    assert [int(row["episode"]) for row in history] == [20, 40, 60]
    assert "double_rate" in history[0]

    report = json.loads((output / "q_learning_m2_results.json").read_text())
    assert report["evaluation"]["q_epsilon"] == 0
    assert set(report["policies"]) == {"random", "dealer_mimic", "basic_strategy_no_double", "basic_strategy", "q_learning_m2"}
    for row in report["policies"].values():
        assert row["episodes"] == 30

    # Running again with the same settings must give exactly the same results.
    second = tmp_path / "run_again"
    run_cli(monkeypatch, second, sab)
    again = json.loads((second / "q_learning_m2_results.json").read_text())
    for r in (report, again):
        r["training_metadata"].pop("training_seconds")
    assert again == report


def test_hilo_command_line_run_saves_a_hilo_agent_and_baselines_match_the_plain_run(tmp_path, monkeypatch):
    run_cli(monkeypatch, tmp_path / "plain", True, card_info="none")
    run_cli(monkeypatch, tmp_path / "hilo", True, card_info="hilo")

    agent, metadata = QLearningAgentM2.load(tmp_path / "hilo" / "q_learning_m2.npz")
    assert agent.card_info == "hilo"
    assert metadata["environment"]["card_info"] == "hilo"

    plain = json.loads((tmp_path / "plain" / "q_learning_m2_results.json").read_text())["policies"]
    hilo = json.loads((tmp_path / "hilo" / "q_learning_m2_results.json").read_text())["policies"]
    # The baselines ignore the count and play the same cards, so their results must be identical.
    for name in ("random", "dealer_mimic", "basic_strategy_no_double", "basic_strategy"):
        assert plain[name] == hilo[name]


def test_hilo_results_go_to_their_own_folder_by_default(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["train_q_learning_m2.py", "--episodes", "40", "--log-every", "20",
                                      "--eval-episodes", "20", "--card-info", "hilo"])
    cli.main()
    assert (tmp_path / "results" / "q_learning_m2" / "q_learning_m2_hilo" / "q_learning_m2.npz").exists()
    assert not (tmp_path / "results" / "q_learning_m2" / "q_learning_m2").exists()
