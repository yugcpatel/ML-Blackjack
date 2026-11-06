from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")   # save pictures to files, don't open a window
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from src.baseline_policies import basic_strategy_policy
from src.q_learning import QLearningAgent

DEALER_CARDS = [2, 3, 4, 5, 6, 7, 8, 9, 10, 1]
DEALER_LABELS = ["2", "3", "4", "5", "6", "7", "8", "9", "10", "A"]
HARD_TOTALS = list(range(4, 22))
SOFT_TOTALS = list(range(12, 22))

UNVISITED, STAND, HIT = 0, 1, 2
GRAY, STAND_COLOR, HIT_COLOR = "#d0d0d0", "#56b4e9", "#e69f00"
AGREE_COLOR, DIFF_COLOR = "#f2f2f2", "#d55e00"

RESULTS_DIR = Path("results/q_learning")


def load_history(results_dir: Path) -> tuple[list[int], list[float]]:
    episodes, rewards = [], []
    with (results_dir / "q_learning_training_history.csv").open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            episodes.append(int(row["episode"]))
            rewards.append(float(row["average_reward"]))
    return episodes, rewards


def load_results(results_dir: Path) -> dict:
    path = results_dir / "q_learning_preliminary_results.json"
    return json.loads(path.read_text(encoding="utf-8"))


def plot_learning_curve(results_dir: Path, figures_dir: Path) -> Path:
    episodes, rewards = load_history(results_dir)
    report = load_results(results_dir)
    policies = report["policies"]
    cfg = report["training_metadata"]["training"]

    fig, ax = plt.subplots(figsize=(8, 5))

    # The learning curve itself: average reward in each block of practice hands.
    ax.plot(episodes, rewards, marker="o", color="tab:blue",
            label="Q-learning during training")

    # Reference lines from the test results.
    ax.axhline(policies["basic_strategy"]["average_reward"], linestyle="--",
               color="tab:green", label="Basic strategy (test)")
    ax.axhline(policies["q_learning"]["average_reward"], linestyle=":",
               color="tab:blue", label="Q-learning (test, no exploring)")
    ax.axhline(policies["dealer_mimic"]["average_reward"], linestyle="--",
               color="tab:orange", label="Dealer mimic (test)")

    ax.set_xlabel("Practice hands")
    ax.set_ylabel("Average reward per hand")
    ax.set_title(f"Q-learning learning curve "
                 f"(alpha {cfg['alpha']}, epsilon {cfg['epsilon']}, seed {cfg['seed']})")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{int(x):,}"))
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")

    fig.text(0.5, 0.01,
             "Training average includes random exploratory moves, so it sits below the test score.",
             ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))

    figures_dir.mkdir(parents=True, exist_ok=True)
    path = figures_dir / "learning_curve.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def policy_grids(agent, ace, totals):
    rng = np.random.default_rng(0)
    agent_grid = np.zeros((len(totals), len(DEALER_CARDS)), dtype=int)
    basic_grid = np.zeros_like(agent_grid)
    for r, total in enumerate(totals):
        for c, dealer in enumerate(DEALER_CARDS):
            if not agent.q_table[total, dealer, ace].any():
                continue
            state = (total, dealer, ace)
            agent_grid[r, c] = HIT if agent.greedy_policy(state) == 1 else STAND
            basic_grid[r, c] = HIT if basic_strategy_policy(state, rng) == 1 else STAND
    return agent_grid, basic_grid


def draw_panel(ax, grid, colors, totals, letters):
    ax.imshow(grid, cmap=ListedColormap(colors), vmin=0, vmax=2, aspect="auto")
    ax.set_xticks(range(len(DEALER_LABELS)))
    ax.set_xticklabels(DEALER_LABELS)
    ax.set_yticks(range(len(totals)))
    ax.set_yticklabels(totals)
    ax.xaxis.tick_top()
    ax.set_xticks(np.arange(-0.5, len(DEALER_LABELS), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(totals), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5)
    ax.tick_params(which="minor", length=0)
    for r in range(grid.shape[0]):
        for c in range(grid.shape[1]):
            if letters[r][c]:
                ax.text(c, r, letters[r][c], ha="center", va="center", fontsize=7)


def plot_policy_heatmap(results_dir: Path, figures_dir: Path) -> Path:
    agent, meta = QLearningAgent.load(results_dir / "q_learning.npz")
    cfg = meta["training"]

    fig, axes = plt.subplots(2, 3, figsize=(13, 10),
                             gridspec_kw={"height_ratios": [len(HARD_TOTALS), len(SOFT_TOTALS)]})
    names = {STAND: "S", HIT: "H"}
    policy_colors = [GRAY, STAND_COLOR, HIT_COLOR]
    diff_colors = [GRAY, AGREE_COLOR, DIFF_COLOR]
    n_visited = n_diff = 0

    for row, (ace, totals, label) in enumerate([(0, HARD_TOTALS, "Hard hands\n(player total)"),
                                                (1, SOFT_TOTALS, "Soft hands\n(player total)")]):
        agent_grid, basic_grid = policy_grids(agent, ace, totals)
        visited = agent_grid != UNVISITED
        differs = visited & (agent_grid != basic_grid)
        diff_grid = np.zeros_like(agent_grid)
        diff_grid[visited] = 1
        diff_grid[differs] = 2
        n_visited += int(visited.sum())
        n_diff += int(differs.sum())

        agent_letters = [[names.get(v, "") for v in r] for r in agent_grid]
        basic_letters = [[names.get(v, "") if agent_grid[i][j] else "" for j, v in enumerate(r)]
                         for i, r in enumerate(basic_grid)]
        diff_letters = [[f"{names[agent_grid[i][j]]}/{names[basic_grid[i][j]]}" if differs[i][j] else ""
                         for j in range(len(DEALER_CARDS))] for i in range(len(totals))]

        draw_panel(axes[row][0], agent_grid, policy_colors, totals, agent_letters)
        draw_panel(axes[row][1], np.where(visited, basic_grid, 0), policy_colors, totals, basic_letters)
        draw_panel(axes[row][2], diff_grid, diff_colors, totals, diff_letters)
        axes[row][0].set_ylabel(label)

    axes[0][0].set_title("Q-learning (greedy)", pad=28)
    axes[0][1].set_title("Basic strategy", pad=28)
    axes[0][2].set_title("Differences (agent / basic)", pad=28)
    for ax in axes[0]:
        ax.set_xlabel("Dealer's up-card", labelpad=6)
        ax.xaxis.set_label_position("top")

    handles = [Patch(color=HIT_COLOR, label="Hit"), Patch(color=STAND_COLOR, label="Stand"),
               Patch(color=DIFF_COLOR, label="Differs from basic strategy"),
               Patch(color=GRAY, label="Never visited")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False)
    fig.suptitle(f"Q-learning vs basic strategy: {n_diff} of {n_visited} situations differ "
                 f"(alpha {cfg['alpha']}, {cfg['episodes']:,} hands, seed {cfg['seed']})", fontsize=12)
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))

    figures_dir.mkdir(parents=True, exist_ok=True)
    path = figures_dir / "policy_heatmap.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Make plots from a saved Q-learning run.")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--figures-dir", type=Path, default=None)
    args = parser.parse_args()
    figures_dir = args.results_dir / "figures"

    print("Saved learning curve:", plot_learning_curve(args.res_dir if hasattr(args, 'res_dir') else args.results_dir, figures_dir))
    print("Saved policy heat map:", plot_policy_heatmap(args.res_dir if hasattr(args, 'res_dir') else args.results_dir, figures_dir))


if __name__ == "__main__":
    main()
