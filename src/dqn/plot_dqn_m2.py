from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from src.dqn.dqn_m2 import DQNAgentM2, encode_state
from src.dqn.train_dqn_m2 import t_critical_95
from src.q_learning.q_learning_m2 import QLearningAgentM2

RESULTS_DIR = Path("results/dqn_m2")
Q_RESULTS_DIRS = [
    Path("results/q_learning_m2/seed1"),
    Path("results/q_learning_m2/seed2"),
    Path("results/q_learning_m2/seed3"),
]
MODEL_NAME = "dqn_none_fixed_bet"
DEALER_CARDS = [2, 3, 4, 5, 6, 7, 8, 9, 10, 1]
DEALER_LABELS = ["2", "3", "4", "5", "6", "7", "8", "9", "10", "A"]
HARD_TOTALS = list(range(4, 22))
SOFT_TOTALS = list(range(12, 22))
UNVISITED, SQ_STAND, SQ_HIT, SQ_DOUBLE = 0, 1, 2, 3
GRAY, STAND_COLOR, HIT_COLOR, DOUBLE_COLOR = "#d0d0d0", "#56b4e9", "#e69f00", "#009e73"


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_history(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def _summary(runs: list[dict], average_key: str) -> dict:
    rewards = [float(run[average_key]) for run in runs]
    ci95 = (
        t_critical_95(len(rewards)) * statistics.stdev(rewards) / len(rewards) ** 0.5
        if len(rewards) > 1 else None
    )
    return {
        "runs": len(runs),
        "mean_average_reward": _mean(rewards),
        "ci95_across_training_seeds": ci95,
        "mean_win_rate": _mean([float(run["win_rate"]) for run in runs]),
        "mean_loss_rate": _mean([float(run["loss_rate"]) for run in runs]),
        "mean_tie_rate": _mean([float(run["tie_rate"]) for run in runs]),
        "mean_double_rate": _mean([float(run["double_rate"]) for run in runs]),
        "mean_per_hand_ci95": _mean(
            [float(run.get("ci95_per_hand", run.get("ci95", 0.0))) for run in runs]
        ),
    }


def collect_comparison(
    results_dir: Path,
    q_run_dirs: list[Path],
) -> dict:
    dqn_raw = _read_json(results_dir / "dqn_m2_comparison.json")
    dqn_runs = [
        {
            "training_seed": run["training_seed"],
            "training_episodes": dqn_raw["settings"]["dqn"]["episodes"],
            "training_seconds": run["training_seconds"],
            "evaluation_seed": run["evaluation_seed"],
            **run["evaluation"],
            "checkpoint": run["checkpoint"],
        }
        for run in dqn_raw["runs"]
        if run["model"] == MODEL_NAME
    ]
    if not dqn_runs:
        raise ValueError(f"No {MODEL_NAME} runs found in the DQN results.")
    if any(run["card_info"] != "none" or run["enable_bet_step"] for run in dqn_raw["runs"]
           if run["model"] == MODEL_NAME):
        raise ValueError("The plotted DQN baseline must use none information and fixed bets.")

    q_runs = []
    for run_dir in q_run_dirs:
        report = _read_json(run_dir / "q_learning_m2_results.json")
        environment = report["training_metadata"]["environment"]
        expected_environment = {
            "num_decks": 6,
            "reshuffle_every_hand": False,
            "penetration": 0.25,
            "sab": True,
            "natural": False,
            "card_info": "none",
            "allow_double": True,
            "enable_bet_step": False,
        }
        if any(environment.get(key) != value for key, value in expected_environment.items()):
            raise ValueError(f"{run_dir} is not a Milestone 2 none-information Q run.")
        q_result = report["policies"]["q_learning_m2"]
        q_runs.append(
            {
                "training_seed": report["training_metadata"]["training"]["seed"],
                "training_episodes": report["training_metadata"]["training"]["episodes"],
                "training_seconds": report["training_metadata"]["training_seconds"],
                "evaluation_seed": q_result["seed"],
                **q_result,
            }
        )

    dqn_metadata = dqn_raw["settings"]
    result = {
        "training_metadata": {
            "algorithm": "PyTorch DQN, STAND/HIT/DOUBLE, fixed one-unit bet",
            "training": dqn_metadata["dqn"],
            "environment": {
                **dqn_metadata["environment"],
                "card_info": "none",
                "enable_bet_step": False,
            },
        },
        "evaluation": {
            "episodes_per_run": dqn_metadata["evaluation_hands_per_run"],
            "dqn_seeds": [run["evaluation_seed"] for run in dqn_runs],
            "q_learning_seeds": [run["evaluation_seed"] for run in q_runs],
            "dqn_training_episodes_per_seed": dqn_metadata["dqn"]["episodes"],
            "q_learning_training_episodes_per_seed": [
                run["training_episodes"] for run in q_runs
            ],
            "note": (
                "Milestone 2 comparison: both agents use a six-deck persistent shoe, "
                "SAB rules, no card information, DOUBLE, and fixed one-unit bets. "
                "Confidence intervals across runs summarize training-seed variability; "
                "per-hand intervals summarize evaluation luck. Training budgets may differ "
                "and are listed here."
            ),
        },
        "agents": {
            "dqn_pytorch": {
                "summary": _summary(dqn_runs, "average_reward"),
                "runs": dqn_runs,
            },
            "q_learning": {
                "summary": _summary(q_runs, "average_reward"),
                "runs": q_runs,
            },
        },
    }
    (results_dir / "dqn_m2_results.json").write_text(
        json.dumps(result, indent=2) + "\n",
        encoding="utf-8",
    )
    return result


def _plot_results_comparison(result: dict, figures_dir: Path) -> Path:
    dqn = result["agents"]["dqn_pytorch"]
    q_learning = result["agents"]["q_learning"]
    groups = [("DQN (PyTorch)", dqn, "#cc79a7"), ("Q-learning", q_learning, "#0072b2")]

    fig, ax = plt.subplots(figsize=(8, 4.8))
    y_positions = [1, 0]
    for y, (label, group, color) in zip(y_positions, groups):
        summary = group["summary"]
        value = summary["mean_average_reward"]
        margin = summary["ci95_across_training_seeds"]
        if margin is None:
            margin = summary["mean_per_hand_ci95"]
        ax.errorbar(value, y, xerr=margin, fmt="o", color=color, capsize=5, markersize=7)
        ax.text(value, y + 0.15, f"{value:+.4f}", ha="center", fontsize=9)
        seed_values = [run["average_reward"] for run in group["runs"]]
        for index, seed_value in enumerate(seed_values):
            ax.scatter(
                seed_value,
                y - 0.12 - 0.04 * index,
                color=color,
                alpha=0.55,
                s=18,
            )

    ax.set_yticks(y_positions)
    ax.set_yticklabels([label for label, _, _ in groups])
    ax.set_xlabel("Average reward per hand (higher is better)")
    ax.set_title("Milestone 2 DQN vs Q-learning")
    ax.axvline(0, color="black", linewidth=0.8, alpha=0.5)
    ax.grid(axis="x", alpha=0.3)
    dqn_budget = result["evaluation"]["dqn_training_episodes_per_seed"]
    q_budgets = result["evaluation"]["q_learning_training_episodes_per_seed"]
    q_budget_label = (
        f"{q_budgets[0]:,}" if len(set(q_budgets)) == 1
        else f"{min(q_budgets):,}-{max(q_budgets):,}"
    )
    fig.text(
        0.5, 0.045,
        "Bars: 95% CI across training seeds; dots: individual seeds.",
        ha="center", fontsize=8,
    )
    fig.text(
        0.5, 0.018,
        f"Same six-deck fixed-bet M2 rules; training hands/seed: DQN {dqn_budget:,}, "
        f"Q-learning {q_budget_label}.",
        ha="center", fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.08, 1, 1))

    figures_dir.mkdir(parents=True, exist_ok=True)
    path = figures_dir / "results_comparison_m2.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def _plot_learning_curves(
    results_dir: Path,
    q_run_dirs: list[Path],
    figures_dir: Path,
) -> Path:
    dqn_histories = []
    for run_dir in (results_dir / MODEL_NAME).glob("seed_*_history.csv"):
        dqn_histories.append((run_dir.stem, _read_history(run_dir)))
    if not dqn_histories:
        raise FileNotFoundError(f"No DQN training histories found under {results_dir / MODEL_NAME}.")

    fig, (ax_reward, ax_double) = plt.subplots(1, 2, figsize=(13, 5))
    for index, (name, history) in enumerate(dqn_histories):
        episodes = [int(row["episode"]) for row in history]
        rewards = [float(row["average_reward"]) for row in history]
        doubles = [float(row["double_rate"]) for row in history]
        label = "DQN (one line per seed)" if index == 0 else None
        ax_reward.plot(episodes, rewards, color="#cc79a7", alpha=0.65, label=label)
        ax_double.plot(episodes, doubles, color="#cc79a7", alpha=0.65, label=label)

    for index, run_dir in enumerate(q_run_dirs):
        history = _read_history(run_dir / "q_learning_m2_training_history.csv")
        episodes = [int(row["episode"]) for row in history]
        rewards = [float(row["average_reward"]) for row in history]
        doubles = [float(row["double_rate"]) for row in history]
        label = "Q-learning (one line per seed)" if index == 0 else None
        ax_reward.plot(episodes, rewards, color="#0072b2", alpha=0.55, label=label)
        ax_double.plot(episodes, doubles, color="#0072b2", alpha=0.55, label=label)

    for ax in (ax_reward, ax_double):
        ax.set_xlabel("Training hands")
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{int(x):,}"))
        ax.grid(alpha=0.3)
        ax.legend(loc="best", fontsize=8)
    ax_reward.set_ylabel("Average reward per hand")
    ax_reward.set_title("Training reward")
    ax_double.set_ylabel("Share of hands doubled")
    ax_double.set_title("Double rate")
    ax_double.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
    fig.suptitle("Milestone 2 training curves: DQN vs Q-learning")
    fig.text(
        0.5,
        0.01,
        "Training reward includes exploratory actions; evaluation uses greedy policies.",
        ha="center",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))

    figures_dir.mkdir(parents=True, exist_ok=True)
    path = figures_dir / "learning_curve_m2.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def _policy_grid(agent, algorithm: str, ace: int, totals: list[int]) -> tuple[np.ndarray, list[list[str]]]:
    grid = np.zeros((len(totals), len(DEALER_CARDS)), dtype=int)
    letters = [["" for _ in DEALER_CARDS] for _ in totals]
    rng = np.random.default_rng(0)
    for row, total in enumerate(totals):
        for column, dealer in enumerate(DEALER_CARDS):
            state = (total, dealer, ace)
            if algorithm == "q":
                if not agent.q_table[total, dealer, ace].any():
                    continue
                move = agent.best_action(state, [0, 1, 2])
                fallback = agent.best_action(state, [0, 1])
            else:
                encoded = encode_state(state, "none", "play", 1.0, num_decks=6)
                move = agent.choose_action(encoded, [0, 1, 2], "play", rng)
                fallback = agent.choose_action(encoded, [0, 1], "play", rng)
            if move == 2:
                grid[row, column] = SQ_DOUBLE
                letters[row][column] = "D/" + ("H" if fallback == 1 else "S")
            elif move == 1:
                grid[row, column] = SQ_HIT
                letters[row][column] = "H"
            else:
                grid[row, column] = SQ_STAND
                letters[row][column] = "S"
    return grid, letters


def _draw_policy_panel(ax, grid: np.ndarray, letters: list[list[str]], totals: list[int]) -> None:
    colors = [GRAY, STAND_COLOR, HIT_COLOR, DOUBLE_COLOR]
    ax.imshow(
        grid,
        cmap=ListedColormap(colors),
        vmin=0,
        vmax=3,
        aspect="auto",
    )
    ax.set_xticks(range(len(DEALER_LABELS)))
    ax.set_xticklabels(DEALER_LABELS)
    ax.set_yticks(range(len(totals)))
    ax.set_yticklabels(totals)
    ax.xaxis.tick_top()
    ax.set_xticks(np.arange(-0.5, len(DEALER_LABELS), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(totals), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.2)
    ax.tick_params(which="minor", length=0)
    for row in range(grid.shape[0]):
        for column in range(grid.shape[1]):
            if letters[row][column]:
                ax.text(column, row, letters[row][column], ha="center", va="center", fontsize=7)


def _plot_policy_comparison(
    results_dir: Path,
    q_run_dirs: list[Path],
    figures_dir: Path,
    reference_seed: int,
) -> Path:
    dqn_path = results_dir / MODEL_NAME / f"seed_{reference_seed}.pt"
    q_dir = next(
        (run_dir for run_dir in q_run_dirs if f"seed{reference_seed}" in run_dir.name),
        q_run_dirs[0],
    )
    dqn_agent, _ = DQNAgentM2.load(dqn_path)
    q_agent, _ = QLearningAgentM2.load(q_dir / "q_learning_m2.npz")

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    panels = [
        (0, HARD_TOTALS, "Hard hands (no usable ace)"),
        (1, SOFT_TOTALS, "Soft hands (usable ace)"),
    ]
    for row, (ace, totals, title) in enumerate(panels):
        q_grid, q_letters = _policy_grid(q_agent, "q", ace, totals)
        dqn_grid, dqn_letters = _policy_grid(dqn_agent, "dqn", ace, totals)
        _draw_policy_panel(axes[row][0], q_grid, q_letters, totals)
        _draw_policy_panel(axes[row][1], dqn_grid, dqn_letters, totals)
        axes[row][0].set_ylabel(title + "\nPlayer total")
        axes[row][1].set_ylabel("Player total")

    axes[0][0].set_title(f"Q-learning (seed {reference_seed})", pad=28)
    axes[0][1].set_title(f"PyTorch DQN (seed {reference_seed})", pad=28)
    for ax in axes[0]:
        ax.set_xlabel("Dealer's up-card", labelpad=6)
        ax.xaxis.set_label_position("top")
    handles = [
        Patch(color=HIT_COLOR, label="Hit"),
        Patch(color=STAND_COLOR, label="Stand"),
        Patch(color=DOUBLE_COLOR, label="Double (D/H or D/S fallback)"),
        Patch(color=GRAY, label="Q state never visited"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, 0.04),
    )
    fig.suptitle("Greedy first-decision policies on the same M2 game", fontsize=12)
    fig.text(
        0.5,
        0.008,
        "D/H or D/S means double when legal; after a hit, use the fallback action. "
        "DQN infers all displayed states.",
        ha="center",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.08, 1, 0.96))

    figures_dir.mkdir(parents=True, exist_ok=True)
    path = figures_dir / "policy_comparison_m2.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build Milestone 2 DQN vs Q-learning results and figures."
    )
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--q-run-dirs", type=Path, nargs="+", default=Q_RESULTS_DIRS)
    parser.add_argument("--reference-seed", type=int, default=1)
    args = parser.parse_args()

    result = collect_comparison(args.results_dir, args.q_run_dirs)
    figures_dir = args.results_dir / "figures"
    print("Saved results:", args.results_dir / "dqn_m2_results.json")
    print("Saved reward comparison:", _plot_results_comparison(result, figures_dir))
    print("Saved learning curves:", _plot_learning_curves(args.results_dir, args.q_run_dirs, figures_dir))
    print(
        "Saved policy comparison:",
        _plot_policy_comparison(args.results_dir, args.q_run_dirs, figures_dir, args.reference_seed),
    )


if __name__ == "__main__":
    main()
