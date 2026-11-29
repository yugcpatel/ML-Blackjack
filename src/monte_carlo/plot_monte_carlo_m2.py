"""Plot Monte Carlo deviation frequency and fixed-bet reward comparisons."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from src.monte_carlo.run_experiments_m2 import OUTPUT_DIR

AGENT_LABELS = {
    "dealer_mimic": "Dealer mimic", "basic_strategy": "Basic strategy",
    "monte_carlo": "Monte Carlo",
    "q_learning": "Q-learning", "dqn": "DQN",
}
BET_STYLES = {
    "monte_carlo_hilo_fixed": ("Fixed 1-unit bet", "#2274a5"),
    "monte_carlo_hilo_ramp": ("Hi-Lo bet ramp", "#bf5804"),
}


def plot_deviations(results_dir: Path, figures_dir: Path) -> None:
    with (results_dir / "deviations_by_count.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not any(row["true_count_bin"] for row in rows):
        return

    figure, (rate_ax, support_ax) = plt.subplots(
        2, 1, sharex=True, figsize=(8, 6), layout="constrained",
    )
    for condition, (label, color) in BET_STYLES.items():
        values = [row for row in rows if row["condition"] == condition]
        if not values:
            continue
        count = [int(row["true_count_bin"]) for row in values]
        rate = [float(row["deviation_fraction"]) for row in values]
        support = [int(row["decisions"]) for row in values]
        rate_ax.plot(count, rate, marker="o", label=label, color=color)
        support_ax.plot(count, support, marker="o", color=color)

    rate_ax.set_title("Monte Carlo decisions that differ from basic strategy", loc="left")
    rate_ax.set_ylabel("Share of decisions")
    rate_ax.yaxis.set_major_formatter(PercentFormatter(1))
    rate_ax.legend(frameon=False)
    support_ax.set_ylabel("Held-out decisions")
    support_ax.set_xlabel("Hi-Lo true-count bin")
    support_ax.set_yscale("log")
    support_ax.set_xticks(range(-6, 7))
    for axis in (rate_ax, support_ax):
        axis.grid(axis="y", alpha=0.25)
    figure.savefig(figures_dir / "deviations_by_count.png", dpi=160)
    plt.close(figure)


def plot_rewards(results_dir: Path, figures_dir: Path) -> None:
    with (results_dir / "summary.csv").open(newline="", encoding="utf-8") as handle:
        rows = [
            row for row in csv.DictReader(handle)
            if row["agent"] in AGENT_LABELS and row["betting"] == "fixed"
            and row["average_reward_ci95_half_width"]
            and (row["agent"] not in ("dealer_mimic", "basic_strategy")
                 or row["card_info"] == "none")
        ]
    if not rows:
        return

    labels = [f"{AGENT_LABELS[row['agent']]} · {row['card_info']}" for row in rows]
    means = [float(row["mean_average_reward"]) for row in rows]
    errors = [float(row["average_reward_ci95_half_width"]) for row in rows]
    positions = range(len(rows))
    figure, axis = plt.subplots(figsize=(8, max(3, 1.4 + 0.43 * len(rows))), layout="constrained")
    axis.errorbar(means, positions, xerr=errors, fmt="o", capsize=3, color="#2274a5")
    axis.axvline(0, color="#8a9099", linewidth=1)
    axis.set_yticks(positions, labels)
    axis.invert_yaxis()
    axis.set_title("Fixed-bet evaluation by agent and card information", loc="left")
    axis.set_xlabel("Mean return per hand in base bet units (95% CI)")
    axis.grid(axis="x", alpha=0.25)
    figure.savefig(figures_dir / "fixed_bet_returns.png", dpi=160)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    figures_dir = args.results_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    plot_deviations(args.results_dir, figures_dir)
    plot_rewards(args.results_dir, figures_dir)


if __name__ == "__main__":
    main()
