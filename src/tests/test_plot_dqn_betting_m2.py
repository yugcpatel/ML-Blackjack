import csv
import json

from src.dqn.dqn_m2 import DQNAgentM2
from src.dqn.plot_betting_comparison_m2 import generate_figures


def _write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_generate_figures_for_fixed_and_learned_results(tmp_path):
    root = tmp_path
    experiment = {
        "rules": {"natural": True},
        "seeds": [1, 2],
        "evaluation_hands": 20,
        "training_hands_by_agent": {"dqn": 10},
    }
    (root / "experiment_summary.json").write_text(
        json.dumps(experiment), encoding="utf-8"
    )

    seed_rows = []
    for condition, bet in (("fixed", 1.0), ("learned", 1.2)):
        for seed in experiment["seeds"]:
            seed_rows.append(
                {
                    "agent": "dqn",
                    "card_info": "hilo",
                    "betting": condition,
                    "protocol_seed": seed,
                    "training_hands": 10,
                    "episodes": 20,
                    "average_reward": -0.02 * seed,
                    "average_bet": bet,
                    "win_rate": 0.4,
                    "loss_rate": 0.5,
                    "tie_rate": 0.1,
                    "double_rate": 0.08,
                }
            )
            run_dir = root / f"dqn_hilo_{condition}" / f"seed_{seed}"
            _write_csv(
                run_dir / "training_history.csv",
                [
                    {
                        "episode": 10,
                        "average_reward": -0.1,
                        "double_rate": 0.08,
                        "average_bet": bet,
                    }
                ],
            )
            agent = DQNAgentM2(
                6,
                allowed_bets=(1,) if condition == "fixed" else (1, 2, 3, 4, 5),
                seed=seed,
            )
            agent.save(
                run_dir / "dqn_m2.pt",
                {"experiment": {"seed": seed}},
            )
            (run_dir / "evaluation.json").write_text(
                json.dumps(
                    {
                        "evaluation": {
                            "episodes": 20,
                            "average_reward": -0.02 * seed,
                            "ci95_per_hand": 0.01,
                            "average_bet": bet,
                        }
                    }
                ),
                encoding="utf-8",
            )
    _write_csv(root / "seed_results.csv", seed_rows)

    paths = generate_figures(root)

    assert [path.name for path in paths] == [
        "compare_betting_modes.png",
        "learning_curve_m2.png",
        "policy_map_m2.png",
        "results_comparison_m2.png",
    ]
    assert all(path.is_file() and path.stat().st_size > 0 for path in paths)
