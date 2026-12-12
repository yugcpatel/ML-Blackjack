import json

import pytest

from src.dqn.plot_agent_comparison_m2 import (
    RULES,
    _load_condition,
    _summarize_history,
    plot_policy_map,
)


def _write_run(root, seed, average_reward, *, rules=None, episodes=100_000):
    path = root / "dqn_none_fixed" / f"seed_{seed}" / "evaluation.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "parameters": {
                    "condition": {
                        "agent": "dqn",
                        "card_info": "none",
                        "betting": "fixed",
                    },
                    "seed": seed,
                    "rules": rules or RULES,
                    "training_hands": 300_000,
                },
                "evaluation": {
                    "episodes": episodes,
                    "seed": seed + 1,
                    "average_reward": average_reward,
                    "average_bet": 1.0,
                    "win_rate": 0.42,
                    "loss_rate": 0.49,
                    "tie_rate": 0.09,
                    "double_rate": 0.05,
                },
            }
        ),
        encoding="utf-8",
    )


def test_load_condition_summarizes_seed_averages_and_ci(tmp_path):
    seeds = (1, 2, 3, 4, 5)
    rewards = (-0.05, -0.04, -0.03, -0.02, -0.01)
    for seed, reward in zip(seeds, rewards):
        _write_run(tmp_path, seed, reward)

    condition = _load_condition(tmp_path, "dqn", "none", seeds, 100_000)

    summary = condition["summary"]
    assert summary["seed_count"] == 5
    assert summary["mean_average_reward"] == pytest.approx(-0.03)
    assert summary["average_reward_ci95_half_width"] == pytest.approx(
        2.776 * 0.0158113883008419 / (5**0.5)
    )
    assert condition["training_hands_per_seed"] == [300_000]


def test_load_condition_rejects_incompatible_rules_and_evaluation_budget(tmp_path):
    _write_run(tmp_path, 1, -0.1, rules={**RULES, "sab": False})
    with pytest.raises(ValueError, match="shared Milestone 2 rules"):
        _load_condition(tmp_path, "dqn", "none", (1,), 100_000)

    _write_run(tmp_path, 2, -0.1, episodes=99_999)
    with pytest.raises(ValueError, match="does not have 100000 evaluation hands"):
        _load_condition(tmp_path, "dqn", "none", (2,), 100_000)


def test_summarize_history_aligns_common_steps_and_reports_seed_ci():
    histories = [
        {
            50_000: {"average_reward": -1.0, "double_rate": 0.1},
            100_000: {"average_reward": value, "double_rate": 0.2},
        }
        for value in (0.0, 0.1, 0.2, 0.3)
    ]
    histories.append({100_000: {"average_reward": 0.4, "double_rate": 0.3}})

    episodes, means, intervals = _summarize_history(histories, "average_reward")

    assert episodes == [100_000]
    assert means == pytest.approx([0.2])
    assert intervals == pytest.approx([2.776 * 0.158113883008419 / (5**0.5)])


def test_exact_card_policy_map_is_not_projected_to_two_dimensions(tmp_path):
    with pytest.raises(ValueError, match="support none and Hi-Lo"):
        plot_policy_map("exact", tmp_path, tmp_path, tmp_path)
