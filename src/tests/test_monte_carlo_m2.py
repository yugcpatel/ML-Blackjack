from __future__ import annotations

import json
import sys

import numpy as np
import pytest

from src.monte_carlo.monte_carlo_m2 import (
    MonteCarloAgentM2,
    MonteCarloConfigM2,
    basic_strategy_action,
    opening_bet,
    state_key,
    train,
)
from src.monte_carlo.run_experiments_m2 import (
    Condition,
    evaluate_tabular,
    main,
    summarize,
    summarize_deviations,
)
from src.q_learning import q_learning_m2
from src.simulator import ACTION_DOUBLE, ACTION_HIT, ACTION_STAND


def test_first_visit_uses_full_state_and_only_legal_actions():
    agent = MonteCarloAgentM2("hilo", gamma=0.5)
    opening = [ACTION_STAND, ACTION_HIT, ACTION_DOUBLE]
    later = [ACTION_STAND, ACTION_HIT]
    obs = (11, 6, 0, -6)
    initial = state_key(obs, opening)
    followup = state_key(obs, later)
    assert initial != followup
    assert initial[-1] == 0
    assert state_key((11, 6, 0, 6), opening)[-1] == 12

    agent.update([
        (initial, ACTION_HIT, 0.0), (followup, ACTION_HIT, 0.0),
        (followup, ACTION_HIT, 2.0),
    ])
    assert agent.visit_counts[followup + (ACTION_HIT,)] == 1
    assert agent.q_table[initial + (ACTION_HIT,)] == 0.5
    assert agent.q_table[followup + (ACTION_HIT,)] == 1.0

    agent.update([(initial, ACTION_DOUBLE, 2.0)])
    assert agent.greedy_action(obs, opening) == ACTION_DOUBLE
    assert agent.greedy_action(obs, later) == ACTION_HIT
    assert basic_strategy_action((18, 6, 1), opening) == ACTION_DOUBLE
    assert basic_strategy_action((18, 6, 1), later) == ACTION_STAND


def test_training_roundtrip_and_scored_hands(tmp_path):
    condition = Condition("monte_carlo", "hilo", "ramp")
    config = MonteCarloConfigM2(episodes=220, seed=101, log_every=100)
    with condition.environment(config.seed) as env:
        assert (env.num_decks, env.reshuffle_every_hand, env.penetration, env.sab) == (
            6, False, 0.25, True,
        )
        assert env.allow_double and env.enable_bet_step and env.card_info == "hilo"
        agent, history = train(env, config, condition.betting)
    assert [row["block_episodes"] for row in history] == [100, 100, 20]
    assert agent.visit_counts[..., ACTION_DOUBLE].sum() > 0
    assert not agent.visit_counts[:, :, :, 0, :, ACTION_DOUBLE].any()

    path = tmp_path / "agent.npz"
    agent.save(path, {"purpose": "test"})
    restored, metadata = MonteCarloAgentM2.load(path)
    assert metadata == {"purpose": "test"}
    np.testing.assert_array_equal(agent.q_table, restored.q_table)
    np.testing.assert_array_equal(agent.visit_counts, restored.visit_counts)

    with condition.environment(42) as env:
        result, decisions = evaluate_tabular(
            env, restored.greedy_action, 200, 42, condition.betting, deviations=True,
        )
    assert result["wins"] + result["losses"] + result["ties"] == 200
    assert sum(row[-1] for row in decisions) >= 200


def test_bet_ramp_reads_predeal_count_and_legal_wagers():
    assert opening_bet((0, 0, 0, -5), [1, 2, 3, 4, 5], "ramp") == 1
    assert opening_bet((0, 0, 0, 6), [1, 2, 3, 4, 5], "ramp") == 5
    assert opening_bet((0, 0, 0, 4), [1, 3, 5], "ramp") == 3
    assert opening_bet((0, 0, 0), [1], "fixed") == 1


def test_interval_and_deviation_support_are_seed_based():
    parameters = {"condition": {"agent": "monte_carlo", "card_info": "hilo"}}
    runs = [
        {
            "parameters": parameters,
            "evaluation": dict(average_reward=reward, win_rate=0.4, loss_rate=0.5,
                               tie_rate=0.1, double_rate=0.05, average_bet=1.0),
            "monte_carlo_decisions": [[16, 10, 0, 1, 2, ACTION_HIT, action, count]],
        }
        for reward, action, count in ((-0.03, ACTION_STAND, 10), (-0.01, ACTION_HIT, 30))
    ]
    row, = summarize(runs)
    assert row["mean_average_reward"] == pytest.approx(-0.02)
    assert row["average_reward_ci95_half_width"] == pytest.approx(0.0196)
    row, = summarize(runs[:1])
    assert row["average_reward_ci95_half_width"] is None
    deviations, bins = summarize_deviations(runs)
    change, = deviations
    assert change["seeds_observing_state"] == 2
    assert change["seeds_with_deviation"] == 1
    assert change["deviation_fraction"] == bins[0]["deviation_fraction"] == 0.25


@pytest.mark.parametrize("supports_hilo", [False, True])
def test_runner_includes_q_learning_hilo_when_available(supports_hilo, tmp_path, monkeypatch):
    class CountAwareAgent:
        def save(self, path, metadata):
            path.write_text(json.dumps(metadata), encoding="utf-8")

        def best_action(self, state, legal):
            assert len(state) == 4 and -6 <= state[3] <= 6
            assert ACTION_STAND in legal
            return ACTION_STAND

    def train_q_learning(env, config):
        assert env.card_info == "hilo"
        assert not env.enable_bet_step
        if not supports_hilo:
            raise ValueError("This version only supports card_info='none'.")
        return CountAwareAgent(), [{"episode": config.episodes}]

    monkeypatch.setattr(q_learning_m2, "train", train_q_learning)
    monkeypatch.setattr(q_learning_m2, "to_state", tuple)
    monkeypatch.setattr(sys, "argv", [
        "run_experiments_m2", "--agents", "monte_carlo", "q_learning",
        "--card-info", "hilo", "--fixed-only", "--seeds", "42", "101",
        "--train-hands", "5", "--eval-hands", "5", "--output-dir", str(tmp_path),
    ])

    main()

    report = json.loads((tmp_path / "experiment_summary.json").read_text(encoding="utf-8"))
    agents = {row["agent"] for row in report["conditions"]}
    assert "monte_carlo" in agents
    assert ("q_learning" in agents) == supports_hilo
    assert any(row["agent"] == "q_learning" for row in report["skipped"]) != supports_hilo
