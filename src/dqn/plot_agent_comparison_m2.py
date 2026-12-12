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
from matplotlib.lines import Line2D
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from src.confidence_intervals import t_critical_95
from src.dqn.dqn_m2 import DQNAgentM2, encode_state
from src.monte_carlo.monte_carlo_m2 import MonteCarloAgentM2, state_key
from src.q_learning.q_learning_m2 import (
    DOUBLE,
    HIT,
    STAND,
    QLearningAgentM2,
    to_state,
)

DEFAULT_RESULTS_DIR = Path("results/dqn_m2")
DEFAULT_PROTOCOL_DIR = Path("results/monte_carlo_m2")
DEFAULT_Q_HILO_DIR = DEFAULT_RESULTS_DIR / "comparison_data"
SEEDS = (42, 101, 2026, 777, 999)
EVALUATION_HANDS = 100_000
RULES = {
    "num_decks": 6,
    "reshuffle_every_hand": False,
    "penetration": 0.25,
    "sab": True,
    "natural": False,
    "allow_double": True,
}
CONDITIONS = (
    ("dqn", "none"),
    ("q_learning", "none"),
    ("monte_carlo", "none"),
    ("dqn", "hilo"),
    ("q_learning", "hilo"),
    ("monte_carlo", "hilo"),
    ("dqn", "exact"),
)
AGENT_LABELS = {
    "dqn": "DQN",
    "q_learning": "Q-learning",
    "monte_carlo": "Monte Carlo",
}
AGENT_COLORS = {
    "dqn": "#cc79a7",
    "q_learning": "#0072b2",
    "monte_carlo": "#009e73",
}
INFO_LABELS = {"none": "None", "hilo": "Hi-Lo", "exact": "Exact"}
DEALER_CARDS = [2, 3, 4, 5, 6, 7, 8, 9, 10, 1]
DEALER_LABELS = ["2", "3", "4", "5", "6", "7", "8", "9", "10", "A"]
HARD_TOTALS = list(range(4, 21))
SOFT_TOTALS = list(range(12, 21))
POLICY_COLORS = ["#d0d0d0", "#56b4e9", "#e69f00", "#009e73"]
POLICY_VALUES = {STAND: 1, HIT: 2, DOUBLE: 3}


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _condition_data_dir(
    agent: str,
    card_info: str,
    protocol_dir: Path,
    q_hilo_dir: Path,
) -> Path:
    return q_hilo_dir if agent == "q_learning" and card_info == "hilo" else protocol_dir


def _condition_run_dir(
    agent: str,
    card_info: str,
    seed: int,
    protocol_dir: Path,
    q_hilo_dir: Path,
) -> Path:
    return (
        _condition_data_dir(agent, card_info, protocol_dir, q_hilo_dir)
        / f"{agent}_{card_info}_fixed"
        / f"seed_{seed}"
    )


def _load_condition(
    results_dir: Path,
    agent: str,
    card_info: str,
    seeds: tuple[int, ...],
    evaluation_hands: int,
) -> dict:
    runs = []
    for seed in seeds:
        path = results_dir / f"{agent}_{card_info}_fixed" / f"seed_{seed}" / "evaluation.json"
        if not path.is_file():
            raise FileNotFoundError(f"Missing evaluation run: {path}")
        report = _read_json(path)
        parameters = report["parameters"]
        expected_condition = {
            "agent": agent,
            "card_info": card_info,
            "betting": "fixed",
        }
        if parameters.get("condition") != expected_condition:
            raise ValueError(f"{path} does not match condition {expected_condition}.")
        if parameters.get("seed") != seed:
            raise ValueError(f"{path} has an unexpected training seed.")
        if parameters.get("rules") != RULES:
            raise ValueError(f"{path} does not use the shared Milestone 2 rules.")
        evaluation = report["evaluation"]
        if evaluation.get("episodes") != evaluation_hands:
            raise ValueError(f"{path} does not have {evaluation_hands} evaluation hands.")
        if not np.isclose(evaluation.get("average_bet", float("nan")), 1.0):
            raise ValueError(f"{path} is not a fixed one-unit bet evaluation.")
        if evaluation.get("seed") is None:
            raise ValueError(f"{path} is missing its evaluation seed.")
        runs.append(
            {
                "training_seed": seed,
                "evaluation_seed": evaluation["seed"],
                "training_hands": parameters["training_hands"],
                **evaluation,
            }
        )

    rewards = [float(run["average_reward"]) for run in runs]
    mean_reward = statistics.mean(rewards)
    ci95 = t_critical_95(len(rewards)) * statistics.stdev(rewards) / len(rewards) ** 0.5
    summary = {
        "seed_count": len(runs),
        "mean_average_reward": mean_reward,
        "average_reward_ci95_half_width": ci95,
        "average_reward_ci95_low": mean_reward - ci95,
        "average_reward_ci95_high": mean_reward + ci95,
    }
    for metric in ("win_rate", "loss_rate", "tie_rate", "double_rate", "average_bet"):
        summary[f"mean_{metric}"] = statistics.mean(float(run[metric]) for run in runs)
    return {
        "agent": agent,
        "card_info": card_info,
        "training_hands_per_seed": sorted({int(run["training_hands"]) for run in runs}),
        "summary": summary,
        "runs": runs,
    }


def collect_comparison(
    protocol_dir: Path = DEFAULT_PROTOCOL_DIR,
    q_hilo_dir: Path = DEFAULT_Q_HILO_DIR,
    seeds: tuple[int, ...] = SEEDS,
    evaluation_hands: int = EVALUATION_HANDS,
) -> dict:
    if len(seeds) < 2:
        raise ValueError("At least two seeds are required to calculate confidence intervals.")
    if len(set(seeds)) != len(seeds):
        raise ValueError("Seeds must be unique.")

    conditions = []
    for agent, card_info in CONDITIONS:
        result_root = _condition_data_dir(agent, card_info, protocol_dir, q_hilo_dir)
        conditions.append(
            _load_condition(result_root, agent, card_info, seeds, evaluation_hands)
        )

    return {
        "protocol": {
            "rules": RULES,
            "seeds": list(seeds),
            "evaluation_hands_per_seed": evaluation_hands,
            "reward_unit": "base betting units per hand",
            "confidence_interval": (
                "mean ± t critical value × sample standard deviation / sqrt(number of seeds); "
                "95% Student's t interval across seed averages"
            ),
        },
        "notes": [
            "All plotted conditions use fixed one-unit bets and the shared six-deck M2 rules.",
            "Training budgets are reported per condition and can differ.",
            "Q-learning Hi-Lo uses 100,000 training hands per seed because the larger run was capped.",
            "Exact-card information is shown for DQN only; tabular exact-card comparisons are not applicable.",
            "Confidence intervals summarize variation across training-seed averages.",
        ],
        "conditions": conditions,
    }


def _condition_label(condition: dict) -> str:
    budgets = condition["training_hands_per_seed"]
    if len(budgets) == 1 and budgets[0] % 1_000_000 == 0:
        budget = f"{budgets[0] // 1_000_000}M"
    elif len(budgets) == 1 and budgets[0] % 1000 == 0:
        budget = f"{budgets[0] // 1000}k"
    else:
        budget = "mixed"
    return (
        f"{INFO_LABELS[condition['card_info']]}\n"
        f"{AGENT_LABELS[condition['agent']]}\n"
        f"{budget} train/seed"
    )


def plot_return_comparison(result: dict, figures_dir: Path) -> Path:
    conditions = result["conditions"]
    positions = [0, 1, 2, 4, 5, 6, 8]
    fig, ax = plt.subplots(figsize=(12, 6))
    for position, condition in zip(positions, conditions):
        summary = condition["summary"]
        color = AGENT_COLORS[condition["agent"]]
        ax.errorbar(
            position,
            summary["mean_average_reward"],
            yerr=summary["average_reward_ci95_half_width"],
            fmt="o",
            color=color,
            capsize=5,
            markersize=7,
            linewidth=1.5,
        )
        seed_rewards = [run["average_reward"] for run in condition["runs"]]
        jitter = np.linspace(-0.10, 0.10, len(seed_rewards))
        ax.scatter(
            position + jitter,
            seed_rewards,
            color=color,
            alpha=0.55,
            s=22,
            zorder=3,
        )

    ax.axvline(3, color="#888888", linewidth=0.8, alpha=0.65)
    ax.axvline(7, color="#888888", linewidth=0.8, alpha=0.65)
    ax.axhline(0, color="black", linewidth=0.8, alpha=0.5)
    ax.set_xticks(positions)
    ax.set_xticklabels([_condition_label(condition) for condition in conditions], fontsize=8)
    ax.set_ylabel("Mean reward per hand (base betting units)")
    ax.set_title("Milestone 2: DQN vs tabular agents")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(
        handles=[
            Line2D([0], [0], marker="o", color=AGENT_COLORS[agent], label=AGENT_LABELS[agent],
                   linestyle="None", markersize=7)
            for agent in ("dqn", "q_learning", "monte_carlo")
        ],
        loc="upper right",
        frameon=False,
        fontsize=8,
    )
    fig.text(
        0.5,
        0.015,
        "Points: individual training seeds; error bars: 95% CI across seed averages. "
        "Evaluation: 100,000 hands per seed, fixed one-unit bets.",
        ha="center",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.055, 1, 0.98))

    figures_dir.mkdir(parents=True, exist_ok=True)
    path = figures_dir / "agent_return_comparison_m2.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def plot_outcome_rates(result: dict, figures_dir: Path) -> Path:
    conditions = result["conditions"]
    labels = [
        f"{INFO_LABELS[item['card_info']]} — {AGENT_LABELS[item['agent']]}"
        for item in conditions
    ]
    metrics = (
        ("mean_win_rate", "Wins", "#009e73"),
        ("mean_tie_rate", "Pushes", "#999999"),
        ("mean_loss_rate", "Losses", "#d55e00"),
    )
    fig, ax = plt.subplots(figsize=(10, 5.5))
    positions = np.arange(len(conditions))
    left = np.zeros(len(conditions))
    for metric, label, color in metrics:
        values = np.asarray([item["summary"][metric] for item in conditions])
        ax.barh(positions, values, left=left, color=color, label=label, height=0.68)
        left += values

    ax.set_yticks(positions)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:.0%}"))
    ax.set_xlabel("Mean share of evaluated hands")
    ax.set_title("Milestone 2 outcome rates by agent and information level")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.22), frameon=False)
    fig.text(
        0.5,
        0.015,
        "Rates are averaged across the same five training seeds; return additionally reflects "
        "DOUBLE payout size.",
        ha="center",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.07, 1, 1))

    figures_dir.mkdir(parents=True, exist_ok=True)
    path = figures_dir / "outcome_rates_m2.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def _read_training_history(path: Path) -> dict[int, dict[str, float]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing training history: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        return {
            int(row["episode"]): {
                "average_reward": float(row["average_reward"]),
                "double_rate": float(row["double_rate"]),
            }
            for row in csv.DictReader(handle)
        }


def _summarize_history(
    histories: list[dict[int, dict[str, float]]],
    metric: str,
) -> tuple[list[int], list[float], list[float]]:
    if len(histories) < 2:
        raise ValueError("At least two seed histories are required for confidence intervals.")
    common_episodes = set(histories[0])
    for history in histories[1:]:
        common_episodes.intersection_update(history)
    if not common_episodes:
        raise ValueError("Training histories have no common logged episode numbers.")

    episodes = sorted(common_episodes)
    means = []
    ci95 = []
    for episode in episodes:
        values = [history[episode][metric] for history in histories]
        means.append(statistics.mean(values))
        ci95.append(
            t_critical_95(len(values))
            * statistics.stdev(values)
            / len(values) ** 0.5
        )
    return episodes, means, ci95


def plot_learning_curves(
    protocol_dir: Path,
    q_hilo_dir: Path,
    figures_dir: Path,
    seeds: tuple[int, ...] = SEEDS,
) -> Path:
    info_levels = ("none", "hilo", "exact")
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex="col")
    legend_handles = [
        Line2D([0], [0], color=AGENT_COLORS[agent], label=AGENT_LABELS[agent])
        for agent in ("dqn", "q_learning", "monte_carlo")
    ]

    for column, card_info in enumerate(info_levels):
        agents = ("dqn",) if card_info == "exact" else (
            "dqn",
            "q_learning",
            "monte_carlo",
        )
        for agent in agents:
            histories = [
                _read_training_history(
                    _condition_run_dir(
                        agent,
                        card_info,
                        seed,
                        protocol_dir,
                        q_hilo_dir,
                    )
                    / "training_history.csv"
                )
                for seed in seeds
            ]
            for row, metric in enumerate(("average_reward", "double_rate")):
                episodes, means, ci95 = _summarize_history(histories, metric)
                x = np.asarray(episodes, dtype=float) / 1_000_000
                y = np.asarray(means)
                margin = np.asarray(ci95)
                axis = axes[row, column]
                axis.plot(x, y, color=AGENT_COLORS[agent], linewidth=1.8)
                axis.fill_between(
                    x,
                    y - margin,
                    y + margin,
                    color=AGENT_COLORS[agent],
                    alpha=0.16,
                    linewidth=0,
                )

        axes[0, column].set_title(INFO_LABELS[card_info])
        axes[1, column].set_xlabel("Training hands")
        axes[1, column].xaxis.set_major_formatter(
            plt.FuncFormatter(lambda value, _: f"{value:g}M")
        )
        for row in range(2):
            axes[row, column].grid(alpha=0.25)
    axes[0, 0].set_ylabel("Mean training reward / hand")
    axes[1, 0].set_ylabel("Double rate")
    for axis in axes[1]:
        axis.yaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:.0%}"))

    fig.suptitle("Milestone 2 learning curves by information level")
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 0.035),
    )
    fig.text(
        0.5,
        0.008,
        "Lines: mean across training seeds; shaded bands: 95% CI. Training reward includes "
        "exploration, and runs stop at their respective budgets.",
        ha="center",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.09, 1, 0.94))

    figures_dir.mkdir(parents=True, exist_ok=True)
    path = figures_dir / "learning_curves_m2.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def _load_policy_agent(
    agent: str,
    card_info: str,
    seed: int,
    protocol_dir: Path,
    q_hilo_dir: Path,
):
    run_dir = _condition_run_dir(
        agent,
        card_info,
        seed,
        protocol_dir,
        q_hilo_dir,
    )
    if agent == "dqn":
        return DQNAgentM2.load(run_dir / "dqn_m2.pt")[0]
    if agent == "q_learning":
        return QLearningAgentM2.load(run_dir / "q_learning_m2.npz")[0]
    return MonteCarloAgentM2.load(run_dir / "monte_carlo_m2.npz")[0]


def _policy_action(
    agent_name: str,
    agent,
    card_info: str,
    obs: tuple[int, ...],
    legal: list[int],
    rng: np.random.Generator,
) -> int | None:
    if agent_name == "dqn":
        encoded = encode_state(obs, card_info, "play", 1.0, num_decks=6)
        return agent.choose_action(encoded, legal, "play", rng)
    if agent_name == "q_learning":
        state = to_state(obs)
        if not agent.q_table[state].any():
            return None
        return agent.best_action(state, legal)

    state = state_key(obs, legal)
    if not agent.visit_counts[state].any():
        return None
    return agent.greedy_action(obs, legal)


def _policy_grid(
    agent_name: str,
    agent,
    card_info: str,
    card_count: int,
    usable_ace: int,
    totals: list[int],
    rng: np.random.Generator,
) -> np.ndarray:
    grid = np.zeros((len(totals), len(DEALER_CARDS)), dtype=int)
    legal = [STAND, HIT, DOUBLE]
    for row, total in enumerate(totals):
        for column, dealer in enumerate(DEALER_CARDS):
            obs = (
                (total, dealer, usable_ace)
                if card_info == "none"
                else (total, dealer, usable_ace, card_count)
            )
            action = _policy_action(agent_name, agent, card_info, obs, legal, rng)
            if action is not None:
                grid[row, column] = POLICY_VALUES[action]
    return grid


def _draw_policy_panel(ax, grid: np.ndarray, totals: list[int]) -> None:
    ax.imshow(
        grid,
        cmap=ListedColormap(POLICY_COLORS),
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
    action_labels = {1: "S", 2: "H", 3: "D"}
    for row in range(grid.shape[0]):
        for column in range(grid.shape[1]):
            value = grid[row, column]
            if value:
                ax.text(
                    column,
                    row,
                    action_labels[value],
                    ha="center",
                    va="center",
                    fontsize=7,
                )


def plot_policy_map(
    card_info: str,
    protocol_dir: Path,
    q_hilo_dir: Path,
    figures_dir: Path,
    reference_seed: int = 42,
) -> Path:
    if card_info not in ("none", "hilo"):
        raise ValueError("Two-dimensional policy maps support none and Hi-Lo information.")
    agents = ("dqn", "q_learning", "monte_carlo")
    loaded_agents = {
        agent: _load_policy_agent(
            agent,
            card_info,
            reference_seed,
            protocol_dir,
            q_hilo_dir,
        )
        for agent in agents
    }
    count = 0
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    panels = (
        (0, HARD_TOTALS, "Hard hands (no usable ace)"),
        (1, SOFT_TOTALS, "Soft hands (usable ace)"),
    )
    for column, agent_name in enumerate(agents):
        axes[0, column].set_title(f"{AGENT_LABELS[agent_name]} (seed {reference_seed})", pad=28)
        for row, (usable_ace, totals, title) in enumerate(panels):
            grid = _policy_grid(
                agent_name,
                loaded_agents[agent_name],
                card_info,
                count,
                usable_ace,
                totals,
                rng,
            )
            _draw_policy_panel(axes[row, column], grid, totals)
            if column == 0:
                axes[row, column].set_ylabel(f"{title}\nPlayer total")

    for axis in axes[0]:
        axis.set_xlabel("Dealer's up-card")
        axis.xaxis.set_label_position("top")
    handles = [
        Patch(color=POLICY_COLORS[2], label="Hit"),
        Patch(color=POLICY_COLORS[1], label="Stand"),
        Patch(color=POLICY_COLORS[3], label="Double"),
        Patch(color=POLICY_COLORS[0], label="Tabular state not visited"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, 0.035),
    )
    qualifier = "Hi-Lo true-count bin 0" if card_info == "hilo" else "no card information"
    fig.suptitle(f"Greedy first-decision policies — {qualifier}", fontsize=12)
    fig.text(
        0.5,
        0.008,
        "D = DOUBLE on the opening two-card hand only. Exact-card DQN is not projected: "
        "its policy also depends on the 10-rank shoe inventory.",
        ha="center",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))

    figures_dir.mkdir(parents=True, exist_ok=True)
    suffix = "none" if card_info == "none" else "hilo_tc_0"
    path = figures_dir / f"policy_map_{suffix}_m2.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build Milestone 2 DQN, Q-learning, and Monte Carlo comparisons."
    )
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--protocol-dir", type=Path, default=DEFAULT_PROTOCOL_DIR)
    parser.add_argument("--q-hilo-dir", type=Path, default=DEFAULT_Q_HILO_DIR)
    parser.add_argument("--reference-seed", type=int, default=42)
    args = parser.parse_args()

    result = collect_comparison(args.protocol_dir, args.q_hilo_dir)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.results_dir / "agent_comparison_m2.json"
    summary_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    figures_dir = args.results_dir / "figures"
    print("Saved summary:", summary_path)
    print("Saved return comparison:", plot_return_comparison(result, figures_dir))
    print("Saved outcome rates:", plot_outcome_rates(result, figures_dir))
    print(
        "Saved learning curves:",
        plot_learning_curves(args.protocol_dir, args.q_hilo_dir, figures_dir),
    )
    for card_info in ("none", "hilo"):
        print(
            "Saved policy map:",
            plot_policy_map(
                card_info,
                args.protocol_dir,
                args.q_hilo_dir,
                figures_dir,
                args.reference_seed,
            ),
        )


if __name__ == "__main__":
    main()
