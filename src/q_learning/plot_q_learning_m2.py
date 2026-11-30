from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from src.q_learning.q_learning_m2 import COUNT_SHIFT, DOUBLE, HIT, STAND, QLearningAgentM2

DEALER_CARDS = [2, 3, 4, 5, 6, 7, 8, 9, 10, 1]          # 1 = Ace, shown last
DEALER_LABELS = ["2", "3", "4", "5", "6", "7", "8", "9", "10", "A"]
HARD_TOTALS = list(range(4, 22))
SOFT_TOTALS = list(range(12, 22))

# What each square of the map can be
UNVISITED, SQ_STAND, SQ_HIT, SQ_DOUBLE = 0, 1, 2, 3
GRAY, STAND_COLOR, HIT_COLOR, DOUBLE_COLOR = "#d0d0d0", "#56b4e9", "#e69f00", "#009e73"

RESULTS_DIR = Path("results/q_learning_m2")


def load_history(run_dir: Path) -> tuple[list[int], list[float], list[float]]:
    episodes, rewards, double_rates = [], [], []
    with (run_dir / "q_learning_m2_training_history.csv").open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            episodes.append(int(row["episode"]))
            rewards.append(float(row["average_reward"]))
            double_rates.append(float(row["double_rate"]))
    return episodes, rewards, double_rates


def load_results(run_dir: Path) -> dict:
    path = run_dir / "q_learning_m2_results.json"
    return json.loads(path.read_text(encoding="utf-8"))


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def plot_learning_curve(run_dirs: list[Path], figures_dir: Path) -> Path:
    reports = [load_results(d) for d in run_dirs]
    baselines = reports[0]["policies"]          # the baselines are identical in every run
    cfg = reports[0]["training_metadata"]["training"]

    fig, (ax_reward, ax_double) = plt.subplots(1, 2, figsize=(13, 5))

    # One thin line per training run (seed).
    for i, run_dir in enumerate(run_dirs):
        episodes, rewards, double_rates = load_history(run_dir)
        label = "Q-learning during training (one line per seed)" if i == 0 else None
        ax_reward.plot(episodes, rewards, marker="o", markersize=3, color="tab:blue", alpha=0.7, label=label)
        ax_double.plot(episodes, double_rates, marker="o", markersize=3, color="tab:blue", alpha=0.7, label=label)

    # Reference lines from the test results (no exploring).
    q_test = [r["policies"]["q_learning_m2"] for r in reports]
    ax_reward.axhline(mean([q["average_reward"] for q in q_test]), linestyle=":", color="black",
                      label="Q-learning, test (average of seeds)")
    if "basic_strategy" in baselines:
        ax_reward.axhline(baselines["basic_strategy"]["average_reward"], linestyle="-.",
                          color="tab:green", label="Basic strategy, with double (test)")
    ax_reward.axhline(baselines["basic_strategy_no_double"]["average_reward"], linestyle="--",
                      color="tab:olive", label="Basic strategy, hit/stand only (test)")
    ax_reward.axhline(baselines["dealer_mimic"]["average_reward"], linestyle="--",
                      color="tab:orange", label="Dealer mimic (test)")
    ax_double.axhline(mean([q["double_rate"] for q in q_test]), linestyle=":", color="black",
                      label="Q-learning, test (average of seeds)")
    if "basic_strategy" in baselines:
        ax_double.axhline(baselines["basic_strategy"]["double_rate"], linestyle="-.",
                          color="tab:green", label="Basic strategy, with double (test)")

    for ax in (ax_reward, ax_double):
        ax.set_xlabel("Practice hands")
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{int(x):,}"))
        ax.grid(alpha=0.3)
        ax.legend(loc="best", fontsize=8)
    ax_reward.set_ylabel("Average reward per hand")
    ax_reward.set_title("Average reward")
    ax_double.set_ylabel("Share of hands where the agent doubles")
    ax_double.set_title("How often the agent doubles")
    ax_double.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))

    fig.suptitle(f"Q-learning with DOUBLE (alpha {cfg['alpha']}, epsilon {cfg['epsilon']}, "
                 f"{len(run_dirs)} seed{'s' if len(run_dirs) > 1 else ''})", fontsize=12)
    fig.text(0.5, 0.01,
             "Training numbers include random exploratory moves, so they sit away from the test lines.",
             ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))

    figures_dir.mkdir(parents=True, exist_ok=True)
    path = figures_dir / "learning_curve_m2.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def slice_by_count(agent, count):
    """Cut a Hi-Lo agent down to one count, so it looks like a 'none' agent."""
    view = QLearningAgentM2(alpha=agent.alpha, epsilon=agent.epsilon, gamma=agent.gamma)
    view.q_table = agent.q_table[:, :, :, count + COUNT_SHIFT, :].copy()
    return view


def policy_cells(agent, ace, totals):
    grid = np.zeros((len(totals), len(DEALER_CARDS)), dtype=int)
    letters = [["" for _ in DEALER_CARDS] for _ in totals]
    for r, total in enumerate(totals):
        for c, dealer in enumerate(DEALER_CARDS):
            if not agent.q_table[total, dealer, ace].any():
                continue                                          # never visited: stays gray
            state = (total, dealer, ace)
            move = agent.best_action(state, [STAND, HIT, DOUBLE])  # first decision: double allowed
            if move == DOUBLE:
                fallback = agent.best_action(state, [STAND, HIT])  # later decisions: double not allowed
                grid[r, c] = SQ_DOUBLE
                letters[r][c] = "D/" + ("H" if fallback == HIT else "S")
            elif move == HIT:
                grid[r, c] = SQ_HIT
                letters[r][c] = "H"
            else:
                grid[r, c] = SQ_STAND
                letters[r][c] = "S"
    return grid, letters


def draw_panel(ax, grid, colors, totals, letters):
    ax.imshow(grid, cmap=ListedColormap(colors), vmin=0, vmax=len(colors) - 1, aspect="auto")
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
                ax.text(c, r, letters[r][c], ha="center", va="center", fontsize=8)


def plot_policy_map(run_dir: Path, figures_dir: Path, count=None) -> Path:
    agent, meta = QLearningAgentM2.load(run_dir / "q_learning_m2.npz")
    suffix = ""
    if agent.q_table.ndim == 5:        # a Hi-Lo table
        agent = slice_by_count(agent, count if count is not None else 0)
        suffix = f"_count{count if count is not None else 0:+d}"
    cfg = meta["training"]
    colors = [GRAY, STAND_COLOR, HIT_COLOR, DOUBLE_COLOR]

    fig, axes = plt.subplots(1, 2, figsize=(13, 9))
    n_double = 0
    panels = [(0, HARD_TOTALS, "Hard hands (no usable ace)"),
              (1, SOFT_TOTALS, "Soft hands (usable ace)")]
    for ax, (ace, totals, title) in zip(axes, panels):
        grid, letters = policy_cells(agent, ace, totals)
        n_double += int((grid == SQ_DOUBLE).sum())
        draw_panel(ax, grid, colors, totals, letters)
        ax.set_title(title, pad=28)
        ax.set_xlabel("Dealer's up-card", labelpad=6)
        ax.xaxis.set_label_position("top")
        ax.set_ylabel("Player total")

    handles = [Patch(color=HIT_COLOR, label="Hit"), Patch(color=STAND_COLOR, label="Stand"),
               Patch(color=DOUBLE_COLOR, label="Double"), Patch(color=GRAY, label="Never visited")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.03))
    fig.suptitle(f"Learned policy at the first decision of a hand: it doubles in {n_double} situations "
                 f"(alpha {cfg['alpha']}, {cfg['episodes']:,} hands, seed {cfg['seed']})", fontsize=12)
    fig.text(0.5, 0.01,
             "D/H = double if allowed (first two cards only), otherwise hit.  "
             "D/S = double if allowed, otherwise stand.",
             ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))

    figures_dir.mkdir(parents=True, exist_ok=True)
    path = figures_dir / f"policy_map_m2{suffix}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_results_comparison(run_dirs: list[Path], figures_dir: Path) -> Path:
    reports = [load_results(d) for d in run_dirs]
    baselines = reports[0]["policies"]
    test_hands = baselines["basic_strategy_no_double"]["episodes"]

    # One row per player: (label, saved test result, color)
    rows = [
        ("Dealer mimic", baselines["dealer_mimic"], "tab:orange"),
        ("Basic strategy (hit/stand only)", baselines["basic_strategy_no_double"], "tab:olive"),
    ]
    if "basic_strategy" in baselines:
        rows.append(("Basic strategy (with double)", baselines["basic_strategy"], "tab:green"))
    for report in reports:
        seed = report["training_metadata"]["training"]["seed"]
        rows.append((f"Q-learning, seed {seed}", report["policies"]["q_learning_m2"], "tab:blue"))

    fig, ax = plt.subplots(figsize=(9, 5))
    ys = list(range(len(rows)))[::-1]                    # first row on top
    for y, (label, result, color) in zip(ys, rows):
        value, margin = result["average_reward"], result["ci95"]
        ax.errorbar(value, y, xerr=margin, fmt="o", color=color, capsize=4)
        ax.text(value, y + 0.25, f"{value:+.4f}", ha="center", fontsize=8)

    # A band around basic strategy, to see which Q-learning bars clear it.
    basic = baselines.get("basic_strategy", baselines["basic_strategy_no_double"])
    ax.axvline(basic["average_reward"], linestyle="--", color="tab:green", alpha=0.6)
    ax.axvspan(basic["average_reward"] - basic["ci95"], basic["average_reward"] + basic["ci95"],
               color="tab:green", alpha=0.12)

    ax.set_yticks(ys)
    ax.set_yticklabels([label for label, _, _ in rows])
    ax.set_xlabel("Average reward per hand (higher is better)")
    ax.set_title(f"Test results on {test_hands:,} hands (bars = 95% margin from luck in the test hands)")
    ax.grid(axis="x", alpha=0.3)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    fig.text(0.5, 0.01,
             "Random (about -0.39) is not shown. Basic strategy here cannot double, so it is not a fair benchmark.",
             ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))

    figures_dir.mkdir(parents=True, exist_ok=True)
    path = figures_dir / "results_comparison_m2.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Make plots from saved Milestone 2 Q-learning runs.")
    parser.add_argument("--run-dirs", type=Path, nargs="+", default=[RESULTS_DIR])
    parser.add_argument("--figures-dir", type=Path, default=RESULTS_DIR / "figures")
    args = parser.parse_args()

    print("Saved learning curve:", plot_learning_curve(args.run_dirs, args.figures_dir))
    print("Saved policy map:", plot_policy_map(args.run_dirs[0], args.figures_dir))
    print("Saved results comparison:", plot_results_comparison(args.run_dirs, args.figures_dir))


if __name__ == "__main__":
    main()