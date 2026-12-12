"""Plot fixed-bet and learned-bet Hi-Lo DQN results from the M2 experiment runner."""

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
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from src.dqn.dqn_m2 import DQNAgentM2, encode_state
from src.simulator import ACTION_DOUBLE, ACTION_HIT, ACTION_STAND

DEFAULT_RESULTS_DIR = Path("results/dqn_m2_hilo_natural_1m")
CONDITIONS = ("fixed", "learned")
CONDITION_LABELS = {"fixed": "Fixed bet", "learned": "Learned bet"}
CONDITION_COLORS = {"fixed": "tab:blue", "learned": "tab:orange"}
DEALER_CARDS = [2, 3, 4, 5, 6, 7, 8, 9, 10, 1]
DEALER_LABELS = ["2", "3", "4", "5", "6", "7", "8", "9", "10", "A"]
HARD_TOTALS = list(range(4, 22))
SOFT_TOTALS = list(range(12, 22))
UNVISITED, SQ_STAND, SQ_HIT, SQ_DOUBLE = 0, 1, 2, 3
GRAY, STAND_COLOR, HIT_COLOR, DOUBLE_COLOR = (
    "#d0d0d0",
    "#56b4e9",
    "#e69f00",
    "#009e73",
)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def _read_inputs(results_dir: Path) -> tuple[dict, dict[str, list[dict[str, str]]]]:
    summary_path = results_dir / "experiment_summary.json"
    seed_results_path = results_dir / "seed_results.csv"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Missing experiment summary: {summary_path}")
    if not seed_results_path.is_file():
        raise FileNotFoundError(f"Missing seed-level results: {seed_results_path}")

    experiment = json.loads(summary_path.read_text(encoding="utf-8"))
    by_condition = {condition: [] for condition in CONDITIONS}
    for row in _read_csv(seed_results_path):
        if (
            row.get("agent") == "dqn"
            and row.get("card_info") == "hilo"
            and row.get("betting") in by_condition
        ):
            by_condition[row["betting"]].append(row)

    if any(not rows for rows in by_condition.values()):
        raise ValueError("Results must include both fixed and learned Hi-Lo DQN conditions.")

    seeds_by_condition: dict[str, list[int]] = {}
    for condition, rows in by_condition.items():
        seeds = [int(row["protocol_seed"]) for row in rows]
        if len(seeds) != len(set(seeds)):
            raise ValueError(f"Duplicate seeds found for the {condition} condition.")
        seeds_by_condition[condition] = sorted(seeds)
    if seeds_by_condition["fixed"] != seeds_by_condition["learned"]:
        raise ValueError("Fixed and learned conditions must contain the same training seeds.")
    if len(seeds_by_condition["fixed"]) < 2:
        raise ValueError("At least two matching seeds are needed to compare the conditions.")

    configured_seeds = sorted(int(seed) for seed in experiment.get("seeds", []))
    if configured_seeds and configured_seeds != seeds_by_condition["fixed"]:
        raise ValueError("Seed-level results do not match experiment_summary.json.")
    if "natural" not in experiment.get("rules", {}):
        raise ValueError("Experiment summary is missing the natural-payout setting.")
    if "training_hands_by_agent" not in experiment:
        raise ValueError("Experiment summary is missing training budgets.")

    evaluation_hands = int(experiment["evaluation_hands"])
    for condition, rows in by_condition.items():
        for row in rows:
            if int(row["episodes"]) != evaluation_hands:
                raise ValueError(
                    f"{condition} seed {row['protocol_seed']} has an unexpected "
                    "evaluation budget."
                )
    return experiment, by_condition


def _training_histories(
    results_dir: Path,
    by_condition: dict[str, list[dict[str, str]]],
) -> dict[str, list[tuple[int, list[dict[str, str]]]]]:
    histories: dict[str, list[tuple[int, list[dict[str, str]]]]] = {}
    reference_steps: list[int] | None = None
    for condition in CONDITIONS:
        condition_histories = []
        rows_by_seed = sorted(
            by_condition[condition], key=lambda row: int(row["protocol_seed"])
        )
        for result in rows_by_seed:
            seed = int(result["protocol_seed"])
            path = (
                results_dir
                / f"dqn_hilo_{condition}"
                / f"seed_{seed}"
                / "training_history.csv"
            )
            if not path.is_file():
                raise FileNotFoundError(f"Missing training history: {path}")
            history = _read_csv(path)
            steps = [int(row["episode"]) for row in history]
            if not steps:
                raise ValueError(f"Training history is empty: {path}")
            if reference_steps is None:
                reference_steps = steps
            elif steps != reference_steps:
                raise ValueError("Training histories must have matching logging steps.")
            if steps[-1] != int(result["training_hands"]):
                raise ValueError(f"Training history does not reach its budget: {path}")
            condition_histories.append((seed, history))
        histories[condition] = condition_histories
    return histories


def _mean(values: list[float]) -> float:
    return statistics.mean(values)


def _summarize_history(
    condition_histories: list[tuple[int, list[dict[str, str]]]],
    metric: str,
) -> tuple[list[int], list[float]]:
    episodes = [int(row["episode"]) for row in condition_histories[0][1]]
    values = np.asarray(
        [
            [float(row[metric]) for row in history]
            for _, history in condition_histories
        ],
        dtype=float,
    )
    return episodes, values.mean(axis=0).tolist()


def plot_compare_betting_modes(
    histories: dict[str, list[tuple[int, list[dict[str, str]]]]],
    by_condition: dict[str, list[dict[str, str]]],
    figures_dir: Path,
    natural: bool,
) -> Path:
    fig, ax = plt.subplots(figsize=(8, 5))
    for condition in CONDITIONS:
        episodes, rewards = _summarize_history(
            histories[condition], "average_reward"
        )
        color = CONDITION_COLORS[condition]
        test_reward = _mean(
            [float(row["average_reward"]) for row in by_condition[condition]]
        )
        ax.plot(
            np.asarray(episodes) / 1e6,
            rewards,
            color=color,
            label=f"{condition} bet (training, {len(histories[condition])}-seed average)",
        )
        ax.axhline(
            test_reward,
            color=color,
            linestyle="--",
            label=f"{condition} bet (test score {test_reward:.4f})",
        )
    payout = "3:2" if natural else "1:1"
    ax.set_xlabel("Training hands (millions)")
    ax.set_ylabel("Average reward per hand")
    ax.set_title(f"DQN with a {payout} payout: fixed bet vs learned bet")
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    path = figures_dir / "compare_betting_modes.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_learning_curve(
    histories: dict[str, list[tuple[int, list[dict[str, str]]]]],
    by_condition: dict[str, list[dict[str, str]]],
    figures_dir: Path,
    natural: bool,
) -> Path:
    fig, (ax_reward, ax_double) = plt.subplots(1, 2, figsize=(13, 5))
    for condition in CONDITIONS:
        color = CONDITION_COLORS[condition]
        test_rows = by_condition[condition]
        reward_label = (
            f"{CONDITION_LABELS[condition]} during training (one line per seed)"
        )
        for index, (_, history) in enumerate(histories[condition]):
            episodes = [int(row["episode"]) for row in history]
            rewards = [float(row["average_reward"]) for row in history]
            double_rates = [float(row["double_rate"]) for row in history]
            label = reward_label if index == 0 else None
            ax_reward.plot(
                episodes,
                rewards,
                marker="o",
                markersize=3,
                color=color,
                alpha=0.7,
                label=label,
            )
            ax_double.plot(
                episodes,
                double_rates,
                marker="o",
                markersize=3,
                color=color,
                alpha=0.7,
                label=label,
            )

        test_reward = _mean(
            [float(row["average_reward"]) for row in test_rows]
        )
        test_double = _mean([float(row["double_rate"]) for row in test_rows])
        ax_reward.axhline(
            test_reward,
            linestyle=":",
            color=color,
            label=f"{CONDITION_LABELS[condition]}, test mean",
        )
        ax_double.axhline(
            test_double,
            linestyle=":",
            color=color,
            label=f"{CONDITION_LABELS[condition]}, test mean",
        )

    for axis in (ax_reward, ax_double):
        axis.set_xlabel("Practice hands")
        axis.xaxis.set_major_formatter(
            plt.FuncFormatter(lambda value, _: f"{int(value):,}")
        )
        axis.grid(alpha=0.3)
        axis.legend(loc="best", fontsize=8)
    ax_reward.set_ylabel("Average reward per hand")
    ax_reward.set_title("Average reward")
    ax_double.set_ylabel("Share of hands where the agent doubles")
    ax_double.set_title("How often the agent doubles")
    ax_double.yaxis.set_major_formatter(
        plt.FuncFormatter(lambda value, _: f"{value:.0%}")
    )
    payout = "3:2" if natural else "1:1"
    seed_count = len(histories["fixed"])
    fig.suptitle(
        f"DQN with DOUBLE and a {payout} payout "
        f"({seed_count} seeds per betting condition)",
        fontsize=12,
    )
    fig.text(
        0.5,
        0.01,
        "Training numbers include random exploratory moves, so they sit away from the test lines.",
        ha="center",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    path = figures_dir / "learning_curve_m2.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _policy_cells(agent: DQNAgentM2, ace: int, totals: list[int], count: int):
    grid = np.zeros((len(totals), len(DEALER_CARDS)), dtype=int)
    letters = [["" for _ in DEALER_CARDS] for _ in totals]
    rng = np.random.default_rng(0)
    for row, total in enumerate(totals):
        for column, dealer in enumerate(DEALER_CARDS):
            obs = (total, dealer, ace, count)
            state = encode_state(
                obs,
                "hilo",
                "play",
                current_bet=1.0,
                num_decks=6,
            )
            move = agent.choose_action(
                state,
                [ACTION_STAND, ACTION_HIT, ACTION_DOUBLE],
                "play",
                rng,
            )
            if move == ACTION_DOUBLE:
                fallback = agent.choose_action(
                    state, [ACTION_STAND, ACTION_HIT], "play", rng
                )
                grid[row, column] = SQ_DOUBLE
                letters[row][column] = (
                    "D/" + ("H" if fallback == ACTION_HIT else "S")
                )
            elif move == ACTION_HIT:
                grid[row, column] = SQ_HIT
                letters[row][column] = "H"
            else:
                grid[row, column] = SQ_STAND
                letters[row][column] = "S"
    return grid, letters


def _draw_policy_panel(ax, grid: np.ndarray, letters: list[list[str]], totals: list[int]):
    colors = [GRAY, STAND_COLOR, HIT_COLOR, DOUBLE_COLOR]
    ax.imshow(
        grid,
        cmap=ListedColormap(colors),
        vmin=UNVISITED,
        vmax=SQ_DOUBLE,
        aspect="auto",
    )
    ax.set_xticks(range(len(DEALER_LABELS)))
    ax.set_xticklabels(DEALER_LABELS)
    ax.set_yticks(range(len(totals)))
    ax.set_yticklabels(totals)
    ax.xaxis.tick_top()
    ax.set_xticks(np.arange(-0.5, len(DEALER_LABELS), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(totals), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5)
    ax.tick_params(which="minor", length=0)
    for row in range(grid.shape[0]):
        for column in range(grid.shape[1]):
            ax.text(
                column,
                row,
                letters[row][column],
                ha="center",
                va="center",
                fontsize=8,
            )


def plot_policy_map(
    results_dir: Path,
    figures_dir: Path,
    reference_seed: int,
    training_hands: int,
) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for row, condition in enumerate(CONDITIONS):
        checkpoint = (
            results_dir
            / f"dqn_hilo_{condition}"
            / f"seed_{reference_seed}"
            / "dqn_m2.pt"
        )
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Missing DQN checkpoint: {checkpoint}")
        agent, _ = DQNAgentM2.load(checkpoint)
        for column, (ace, totals, title) in enumerate(
            (
                (0, HARD_TOTALS, "Hard hands (no usable ace)"),
                (1, SOFT_TOTALS, "Soft hands (usable ace)"),
            )
        ):
            grid, letters = _policy_cells(agent, ace, totals, count=0)
            ax = axes[row][column]
            _draw_policy_panel(ax, grid, letters, totals)
            ax.set_title(title, pad=28)
            ax.set_xlabel("Dealer's up-card", labelpad=6)
            ax.xaxis.set_label_position("top")
            ax.set_ylabel("Player total")
        axes[row][0].text(
            -0.15,
            0.5,
            CONDITION_LABELS[condition],
            transform=axes[row][0].transAxes,
            rotation=90,
            va="center",
            ha="center",
            fontsize=10,
        )

    handles = [
        Patch(color=HIT_COLOR, label="Hit"),
        Patch(color=STAND_COLOR, label="Stand"),
        Patch(color=DOUBLE_COLOR, label="Double"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 0.04),
    )
    fig.suptitle(
        f"Hi-Lo DQN first-decision policies at count 0 "
        f"(seed {reference_seed}, {training_hands:,} training hands)",
        fontsize=12,
    )
    fig.text(
        0.5,
        0.01,
        "D/H = double if allowed (first two cards only), otherwise hit. "
        "D/S = double if allowed, otherwise stand.",
        ha="center",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    path = figures_dir / "policy_map_m2.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_results_comparison(
    results_dir: Path,
    by_condition: dict[str, list[dict[str, str]]],
    figures_dir: Path,
    evaluation_hands: int,
) -> Path:
    rows = []
    for condition in CONDITIONS:
        for result in sorted(
            by_condition[condition], key=lambda row: int(row["protocol_seed"])
        ):
            seed = int(result["protocol_seed"])
            evaluation_path = (
                results_dir
                / f"dqn_hilo_{condition}"
                / f"seed_{seed}"
                / "evaluation.json"
            )
            if not evaluation_path.is_file():
                raise FileNotFoundError(f"Missing DQN evaluation: {evaluation_path}")
            report = json.loads(evaluation_path.read_text(encoding="utf-8"))
            evaluation = report["evaluation"]
            if evaluation.get("episodes") != evaluation_hands:
                raise ValueError(f"Unexpected evaluation budget in {evaluation_path}.")
            rows.append(
                {
                    "condition": condition,
                    "seed": seed,
                    "reward": float(evaluation["average_reward"]),
                    "ci95": float(evaluation["ci95_per_hand"]),
                    "average_bet": float(evaluation["average_bet"]),
                }
            )

    fig, ax = plt.subplots(figsize=(9, 5))
    ys = list(range(len(rows)))[::-1]
    for y, row in zip(ys, rows):
        condition = row["condition"]
        ax.errorbar(
            row["reward"],
            y,
            xerr=row["ci95"],
            fmt="o",
            color=CONDITION_COLORS[condition],
            capsize=4,
        )
        ax.text(
            row["reward"],
            y + 0.25,
            f"{row['reward']:+.4f}",
            ha="center",
            fontsize=8,
        )
    for condition in CONDITIONS:
        rewards = [row["reward"] for row in rows if row["condition"] == condition]
        ax.axvline(
            _mean(rewards),
            linestyle="--",
            color=CONDITION_COLORS[condition],
            alpha=0.6,
        )

    ax.set_yticks(ys)
    ax.set_yticklabels(
        [
            f"{CONDITION_LABELS[row['condition']]}, seed {row['seed']} "
            f"(bet {row['average_bet']:.2f})"
            for row in rows
        ]
    )
    ax.set_xlabel("Average reward per hand (higher is better)")
    ax.set_title(
        f"Test results ({evaluation_hands:,} hands per seed; "
        "bars = 95% test-hand margin)"
    )
    ax.grid(axis="x", alpha=0.3)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color=CONDITION_COLORS[condition],
            linestyle="--",
            label=f"{CONDITION_LABELS[condition]} (mean)",
        )
        for condition in CONDITIONS
    ]
    ax.legend(handles=handles, frameon=False, loc="best", fontsize=8)
    fig.tight_layout()
    path = figures_dir / "results_comparison_m2.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def generate_figures(results_dir: Path, reference_seed: int | None = None) -> list[Path]:
    experiment, by_condition = _read_inputs(results_dir)
    histories = _training_histories(results_dir, by_condition)
    figures_dir = results_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    natural = bool(experiment["rules"]["natural"])
    training_hands = int(experiment["training_hands_by_agent"]["dqn"])
    evaluation_hands = int(experiment["evaluation_hands"])
    if reference_seed is None:
        reference_seed = int(experiment["seeds"][0])
    if reference_seed not in {
        int(row["protocol_seed"]) for row in by_condition["fixed"]
    }:
        raise ValueError(f"Reference seed {reference_seed} is not in the results.")

    return [
        plot_compare_betting_modes(histories, by_condition, figures_dir, natural),
        plot_learning_curve(histories, by_condition, figures_dir, natural),
        plot_policy_map(results_dir, figures_dir, reference_seed, training_hands),
        plot_results_comparison(
            results_dir, by_condition, figures_dir, evaluation_hands
        ),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--reference-seed", type=int)
    args = parser.parse_args()
    for path in generate_figures(args.results_dir, args.reference_seed):
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
