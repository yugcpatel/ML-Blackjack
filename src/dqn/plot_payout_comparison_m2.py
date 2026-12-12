"""Compare saved 1:1 and 3:2 DQN learned-bet results."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.confidence_intervals import t_critical_95

DEFAULT_ONE_TO_ONE_DIR = Path("results/dqn_m2_learned_bets_1to1_300k_3seeds")
DEFAULT_THREE_TO_TWO_DIR = Path("results/dqn_m2_learned_bets_natural_300k_3seeds")
DEFAULT_OUTPUT_DIR = Path(
    "results/dqn_m2_learned_bets_payout_comparison_300k_3seeds/figures"
)
INFO_LEVELS = ("none", "hilo", "exact")
INFO_LABELS = {"none": "No count", "hilo": "Hi-Lo", "exact": "Exact cards"}
PAYOUT_COLORS = {"1:1": "#0072b2", "3:2": "#d55e00"}
PAYOUT_MARKERS = {"1:1": "o", "3:2": "s"}


def _read_results(results_dir: Path, *, natural: bool) -> tuple[dict, dict]:
    path = results_dir / "dqn_m2_comparison.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing DQN comparison results: {path}")
    report = json.loads(path.read_text(encoding="utf-8"))
    settings = report.get("settings")
    if not isinstance(settings, dict):
        raise ValueError(f"Missing settings in {path}.")

    required_settings = (
        "dqn",
        "environment",
        "training_seeds",
        "evaluation_seeds",
        "evaluation_hands_per_run",
        "selected_models",
    )
    if any(key not in settings for key in required_settings):
        raise ValueError(f"Incomplete DQN settings in {path}.")
    if settings["environment"].get("natural") is not natural:
        payout = "3:2" if natural else "1:1"
        raise ValueError(f"{path} is not configured for a {payout} payout.")

    train_seeds = [int(seed) for seed in settings["training_seeds"]]
    eval_seeds = [int(seed) for seed in settings["evaluation_seeds"]]
    if (
        len(train_seeds) < 2
        or len(train_seeds) != len(eval_seeds)
        or len(set(train_seeds)) != len(train_seeds)
        or len(set(eval_seeds)) != len(eval_seeds)
    ):
        raise ValueError(f"Invalid training/evaluation seeds in {path}.")
    expected_models = {f"dqn_{info}_learned_bet" for info in INFO_LEVELS}
    if set(settings["selected_models"]) != expected_models:
        raise ValueError(f"Expected learned-bet models for all card information levels in {path}.")

    evaluation_hands = int(settings["evaluation_hands_per_run"])
    expected_eval_seed = dict(zip(train_seeds, eval_seeds))
    by_info = {info: {} for info in INFO_LEVELS}
    runs = report.get("runs")
    if not isinstance(runs, list):
        raise ValueError(f"Missing DQN runs in {path}.")
    for run in runs:
        info = run.get("card_info")
        seed = int(run["training_seed"])
        if info not in by_info or seed not in expected_eval_seed:
            raise ValueError(f"Unexpected DQN run entry in {path}.")
        if run.get("model") != f"dqn_{info}_learned_bet" or not run.get("learned_bet_sizing"):
            raise ValueError(f"Run is not a learned-bet model in {path}.")
        evaluation = run.get("evaluation")
        if not isinstance(evaluation, dict):
            raise ValueError(f"Missing evaluation data for {info}, seed {seed} in {path}.")
        evaluation_seed = int(run["evaluation_seed"])
        if (
            evaluation_seed != expected_eval_seed[seed]
            or int(evaluation.get("seed", -1)) != evaluation_seed
            or int(evaluation.get("episodes", -1)) != evaluation_hands
        ):
            raise ValueError(f"Mismatched evaluation metadata for {info}, seed {seed} in {path}.")
        if seed in by_info[info]:
            raise ValueError(f"Duplicate {info} run for seed {seed} in {path}.")
        by_info[info][seed] = {
            "reward": float(evaluation["average_reward"]),
            "average_bet": float(evaluation["average_bet"]),
            "evaluation_seed": evaluation_seed,
        }

    for info in INFO_LEVELS:
        if set(by_info[info]) != set(train_seeds):
            raise ValueError(f"Incomplete {info} runs in {path}.")
    return settings, by_info


def _validate_matching_runs(settings_11: dict, settings_32: dict) -> None:
    for key in (
        "dqn",
        "training_seeds",
        "evaluation_seeds",
        "evaluation_hands_per_run",
        "selected_models",
    ):
        if settings_11[key] != settings_32[key]:
            raise ValueError(f"1:1 and 3:2 runs have mismatched {key}.")
    environment_11 = {
        key: value
        for key, value in settings_11["environment"].items()
        if key != "natural"
    }
    environment_32 = {
        key: value
        for key, value in settings_32["environment"].items()
        if key != "natural"
    }
    if environment_11 != environment_32:
        raise ValueError("1:1 and 3:2 runs use different environment settings.")


def _mean_ci(values: list[float]) -> tuple[float, float]:
    mean = statistics.mean(values)
    half_width = (
        t_critical_95(len(values)) * statistics.stdev(values) / len(values) ** 0.5
    )
    return mean, half_width


def _plot_heldout_rewards(
    by_payout: dict[str, dict],
    seeds: list[int],
    output_dir: Path,
) -> Path:
    fig, ax = plt.subplots(figsize=(9, 5.5))
    positions = np.arange(len(INFO_LEVELS), dtype=float)
    offset = 0.12
    for payout, shift in (("1:1", -offset), ("3:2", offset)):
        means, errors = [], []
        for index, info in enumerate(INFO_LEVELS):
            rewards = [by_payout[payout][info][seed]["reward"] for seed in seeds]
            mean, half_width = _mean_ci(rewards)
            means.append(mean)
            errors.append(half_width)
            jitter = np.linspace(-0.035, 0.035, len(rewards))
            ax.scatter(
                np.full(len(rewards), positions[index] + shift) + jitter,
                rewards,
                color=PAYOUT_COLORS[payout],
                marker=PAYOUT_MARKERS[payout],
                alpha=0.55,
                s=30,
            )
        ax.errorbar(
            positions + shift,
            means,
            yerr=errors,
            fmt=PAYOUT_MARKERS[payout],
            color=PAYOUT_COLORS[payout],
            capsize=4,
            markersize=7,
            linewidth=1.5,
            label=f"{payout} mean, 95% CI",
        )
    ax.axhline(0, color="black", linewidth=0.8, alpha=0.65)
    ax.set_xticks(positions, [INFO_LABELS[info] for info in INFO_LEVELS])
    ax.set_ylabel("Average reward per hand (base betting units)")
    ax.set_title(
        "DQN learned-bet evaluation by payout and card information\n"
        "Held-out hands per seed; matched training seeds"
    )
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    fig.text(
        0.5,
        0.01,
        "Dots are individual seed evaluations; error bars are Student-t 95% CIs across seeds.",
        ha="center",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    path = output_dir / "heldout_reward_by_payout.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def _plot_paired_change(
    by_payout: dict[str, dict],
    seeds: list[int],
    output_dir: Path,
) -> Path:
    fig, ax = plt.subplots(figsize=(9, 5.5))
    positions = np.arange(len(INFO_LEVELS), dtype=float)
    for index, info in enumerate(INFO_LEVELS):
        deltas = [
            by_payout["3:2"][info][seed]["reward"]
            - by_payout["1:1"][info][seed]["reward"]
            for seed in seeds
        ]
        mean, half_width = _mean_ci(deltas)
        jitter = np.linspace(-0.055, 0.055, len(deltas))
        ax.scatter(
            np.full(len(deltas), positions[index]) + jitter,
            deltas,
            color="#009e73",
            alpha=0.65,
            s=35,
        )
        ax.errorbar(
            positions[index],
            mean,
            yerr=half_width,
            fmt="D",
            color="#007f5f",
            capsize=5,
            markersize=7,
            linewidth=1.5,
            label="Mean paired change, 95% CI" if index == 0 else None,
        )
    ax.axhline(0, color="black", linewidth=1, alpha=0.7)
    ax.set_xticks(positions, [INFO_LABELS[info] for info in INFO_LEVELS])
    ax.set_ylabel("3:2 minus 1:1 reward per hand")
    ax.set_title("Paired change in held-out reward from 1:1 to 3:2\nPositive values favor 3:2")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    fig.text(
        0.5,
        0.01,
        "Dots pair the same training and evaluation seeds; intervals are Student-t 95% CIs.",
        ha="center",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    path = output_dir / "paired_payout_change.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def _plot_average_wagers(
    by_payout: dict[str, dict],
    seeds: list[int],
    output_dir: Path,
) -> Path:
    fig, ax = plt.subplots(figsize=(9, 5.5))
    positions = np.arange(len(INFO_LEVELS), dtype=float)
    offset = 0.12
    wager_values = []
    for payout, shift in (("1:1", -offset), ("3:2", offset)):
        means, errors = [], []
        for index, info in enumerate(INFO_LEVELS):
            wagers = [by_payout[payout][info][seed]["average_bet"] for seed in seeds]
            wager_values.extend(wagers)
            mean, half_width = _mean_ci(wagers)
            means.append(mean)
            errors.append(half_width)
            jitter = np.linspace(-0.035, 0.035, len(wagers))
            ax.scatter(
                np.full(len(wagers), positions[index] + shift) + jitter,
                wagers,
                color=PAYOUT_COLORS[payout],
                marker=PAYOUT_MARKERS[payout],
                alpha=0.55,
                s=30,
            )
        ax.errorbar(
            positions + shift,
            means,
            yerr=errors,
            fmt=PAYOUT_MARKERS[payout],
            color=PAYOUT_COLORS[payout],
            capsize=4,
            markersize=7,
            linewidth=1.5,
            label=f"{payout} mean, 95% CI",
        )
    spread = max(wager_values) - min(wager_values)
    padding = max(0.1, spread * 0.15)
    ax.set_ylim(max(0, min(wager_values) - padding), max(wager_values) + padding)
    ax.set_xticks(positions, [INFO_LABELS[info] for info in INFO_LEVELS])
    ax.set_ylabel("Average wager (base betting units)")
    ax.set_title("Average wager selected by learned-bet DQN\nHeld-out evaluation")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    fig.text(
        0.5,
        0.01,
        "A mean wager of 1.0 indicates the policy stayed at the minimum wager.",
        ha="center",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    path = output_dir / "average_wager_by_payout.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def _read_training_history(
    results_dir: Path,
    info: str,
    seed: int,
    training_hands: int,
) -> tuple[list[int], list[float]]:
    path = results_dir / f"dqn_{info}_learned_bet" / f"seed_{seed}_history.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Missing training history: {path}")
    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError(f"Training history is empty: {path}")
    steps = [int(row["episode"]) for row in rows]
    rewards = [float(row["average_reward"]) for row in rows]
    if steps[-1] != training_hands:
        raise ValueError(f"Training history does not reach its budget: {path}")
    return steps, rewards


def _plot_training_curves(
    by_payout: dict[str, dict],
    settings_by_payout: dict[str, dict],
    results_dirs: dict[str, Path],
    seeds: list[int],
    output_dir: Path,
) -> Path:
    training_hands = int(settings_by_payout["1:1"]["dqn"]["episodes"])
    fig, axes = plt.subplots(1, len(INFO_LEVELS), figsize=(15, 4.8), sharey=True)
    for ax, info in zip(axes, INFO_LEVELS):
        for payout in ("1:1", "3:2"):
            histories = []
            reference_steps = None
            for seed in seeds:
                steps, rewards = _read_training_history(
                    results_dirs[payout], info, seed, training_hands
                )
                if reference_steps is None:
                    reference_steps = steps
                elif steps != reference_steps:
                    raise ValueError(
                        f"Training log steps differ for {payout}, {info}, seed {seed}."
                    )
                histories.append(rewards)
            matrix = np.asarray(histories)
            means = matrix.mean(axis=0)
            half_widths = np.asarray(
                [
                    t_critical_95(len(seeds))
                    * statistics.stdev(column)
                    / len(seeds) ** 0.5
                    for column in matrix.T
                ]
            )
            ax.plot(reference_steps, means, color=PAYOUT_COLORS[payout], label=payout)
            ax.fill_between(
                reference_steps,
                means - half_widths,
                means + half_widths,
                color=PAYOUT_COLORS[payout],
                alpha=0.16,
            )
        ax.set_title(INFO_LABELS[info])
        ax.set_xlabel("Training hands")
        ticks = np.linspace(reference_steps[0], reference_steps[-1], min(4, len(reference_steps)))
        ax.set_xticks(ticks, [f"{int(tick / 1000)}k" for tick in ticks])
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Training-block average reward per hand")
    axes[-1].legend(title="Natural payout", frameon=False)
    fig.suptitle("DQN training reward by payout and information level", y=1.02)
    fig.text(
        0.5,
        -0.02,
        "Curves show mean and Student-t 95% CI across seeds. Training includes exploration; use held-out results for performance.",
        ha="center",
        fontsize=8,
    )
    fig.tight_layout()
    path = output_dir / "training_curves_by_payout.png"
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return path


def generate_figures(
    one_to_one_dir: Path = DEFAULT_ONE_TO_ONE_DIR,
    three_to_two_dir: Path = DEFAULT_THREE_TO_TWO_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> list[Path]:
    settings_11, results_11 = _read_results(one_to_one_dir, natural=False)
    settings_32, results_32 = _read_results(three_to_two_dir, natural=True)
    _validate_matching_runs(settings_11, settings_32)

    seeds = [int(seed) for seed in settings_11["training_seeds"]]
    for info in INFO_LEVELS:
        for seed in seeds:
            if (
                results_11[info][seed]["evaluation_seed"]
                != results_32[info][seed]["evaluation_seed"]
            ):
                raise ValueError(f"Evaluation seeds differ for {info}, seed {seed}.")

    output_dir.mkdir(parents=True, exist_ok=True)
    by_payout = {"1:1": results_11, "3:2": results_32}
    settings_by_payout = {"1:1": settings_11, "3:2": settings_32}
    results_dirs = {"1:1": one_to_one_dir, "3:2": three_to_two_dir}
    return [
        _plot_heldout_rewards(by_payout, seeds, output_dir),
        _plot_paired_change(by_payout, seeds, output_dir),
        _plot_average_wagers(by_payout, seeds, output_dir),
        _plot_training_curves(
            by_payout, settings_by_payout, results_dirs, seeds, output_dir
        ),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--one-to-one-dir", type=Path, default=DEFAULT_ONE_TO_ONE_DIR)
    parser.add_argument("--three-to-two-dir", type=Path, default=DEFAULT_THREE_TO_TWO_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    for path in generate_figures(
        args.one_to_one_dir,
        args.three_to_two_dir,
        args.output_dir,
    ):
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
