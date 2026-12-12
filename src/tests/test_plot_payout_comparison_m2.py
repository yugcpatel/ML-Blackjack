import csv
import json

import pytest

from src.dqn.plot_payout_comparison_m2 import generate_figures


INFO_LEVELS = ("none", "hilo", "exact")
SEEDS = (42, 101, 2026)
EVAL_SEEDS = (955475868, 401559344, 4291099476)


def _write_run(root, natural):
    root.mkdir(parents=True, exist_ok=True)
    settings = {
        "dqn": {"episodes": 20, "log_every": 10},
        "environment": {"num_decks": 6, "natural": natural},
        "training_seeds": list(SEEDS),
        "evaluation_seeds": list(EVAL_SEEDS),
        "evaluation_hands_per_run": 12,
        "selected_models": [
            f"dqn_{info}_learned_bet" for info in INFO_LEVELS
        ],
    }
    runs = []
    for info_index, info in enumerate(INFO_LEVELS):
        for seed_index, (seed, eval_seed) in enumerate(zip(SEEDS, EVAL_SEEDS)):
            runs.append(
                {
                    "model": f"dqn_{info}_learned_bet",
                    "card_info": info,
                    "learned_bet_sizing": True,
                    "training_seed": seed,
                    "evaluation_seed": eval_seed,
                    "evaluation": {
                        "episodes": 12,
                        "seed": eval_seed,
                        "average_reward": -0.1 + (0.02 * info_index) + (0.01 * seed_index)
                        + (0.02 if natural else 0.0),
                        "average_bet": 1.0,
                    },
                }
            )
            history_path = (
                root / f"dqn_{info}_learned_bet" / f"seed_{seed}_history.csv"
            )
            history_path.parent.mkdir(parents=True, exist_ok=True)
            with history_path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(
                    file,
                    fieldnames=("episode", "average_reward"),
                )
                writer.writeheader()
                writer.writerows(
                    (
                        {"episode": 10, "average_reward": -0.2},
                        {"episode": 20, "average_reward": -0.1},
                    )
                )
    (root / "dqn_m2_comparison.json").write_text(
        json.dumps({"settings": settings, "runs": runs}),
        encoding="utf-8",
    )


def test_generate_payout_comparison_figures(tmp_path):
    one_to_one = tmp_path / "one_to_one"
    three_to_two = tmp_path / "three_to_two"
    _write_run(one_to_one, natural=False)
    _write_run(three_to_two, natural=True)

    paths = generate_figures(
        one_to_one,
        three_to_two,
        tmp_path / "figures",
    )

    assert [path.name for path in paths] == [
        "heldout_reward_by_payout.png",
        "paired_payout_change.png",
        "average_wager_by_payout.png",
        "training_curves_by_payout.png",
    ]
    assert all(path.is_file() and path.stat().st_size > 0 for path in paths)


def test_rejects_mismatched_evaluation_seeds(tmp_path):
    one_to_one = tmp_path / "one_to_one"
    three_to_two = tmp_path / "three_to_two"
    _write_run(one_to_one, natural=False)
    _write_run(three_to_two, natural=True)

    path = three_to_two / "dqn_m2_comparison.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    report["runs"][0]["evaluation_seed"] = 123
    path.write_text(json.dumps(report), encoding="utf-8")

    with pytest.raises(ValueError, match="Mismatched evaluation metadata"):
        generate_figures(one_to_one, three_to_two, tmp_path / "figures")
