from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path
import statistics
import time

from src.dqn.dqn_m2 import DQNConfigM2, config_dict, evaluate as evaluate_dqn, save_json, train
from src.q_learning.q_learning_m2 import (
    QLearningConfigM2,
    train as train_q,
)
from src.q_learning.train_q_learning_m2 import evaluate as evaluate_q
from src.simulator import make_environment

DEFAULT_TRAIN_SEEDS = [42, 101, 2026, 777, 999]
DEFAULT_EVAL_SEEDS = [2026, 2027, 2028, 2029, 2030]
MODEL_SPECS = [
    ("dqn_none_learned_bet", "none", True),
    ("dqn_hilo_learned_bet", "hilo", True),
    ("dqn_exact_learned_bet", "exact", True),
    ("dqn_none_fixed_bet", "none", False),
]
T_CRITICAL_95 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
    6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
    11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
    16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
    21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060,
    26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042,
}


def t_critical_95(sample_size: int) -> float:
    if sample_size < 2:
        raise ValueError("At least two training seeds are required for a seed-level CI.")
    return T_CRITICAL_95.get(sample_size - 1, 1.96)


def describe_environment(env) -> dict:
    return {
        "num_decks": env.num_decks,
        "reshuffle_every_hand": env.reshuffle_every_hand,
        "penetration": env.penetration,
        "sab": env.sab,
        "natural": env.natural,
        "card_info": env.card_info,
        "allow_double": env.allow_double,
        "enable_bet_step": env.enable_bet_step,
        "allowed_bets": list(env.allowed_bets),
    }


def _write_rows(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _summarize_runs(runs: list[dict]) -> dict:
    grouped: dict[str, list[dict]] = {}
    for run in runs:
        grouped.setdefault(run["model"], []).append(run["evaluation"])

    summary = {}
    for model, evaluations in grouped.items():
        rewards = [row["average_reward"] for row in evaluations]
        mean = sum(rewards) / len(rewards)
        ci95 = (
            t_critical_95(len(rewards)) * statistics.stdev(rewards) / len(rewards) ** 0.5
            if len(rewards) > 1 else None
        )
        summary[model] = {
            "training_runs": len(rewards),
            "mean_average_reward": mean,
            "ci95_across_training_seeds": ci95,
            "mean_win_rate": sum(row["win_rate"] for row in evaluations) / len(evaluations),
            "mean_loss_rate": sum(row["loss_rate"] for row in evaluations) / len(evaluations),
            "mean_tie_rate": sum(row["tie_rate"] for row in evaluations) / len(evaluations),
            "mean_double_rate": sum(row["double_rate"] for row in evaluations) / len(evaluations),
            "mean_bet": sum(row.get("average_bet", 1.0) for row in evaluations) / len(evaluations),
        }
    return summary


def _run_dqn_task(task: dict) -> tuple[dict, list[dict]]:
    """Train and evaluate a single DQN (model, seed) configuration."""
    model_name = task["model_name"]
    card_info = task["card_info"]
    bet_step = task["bet_step"]
    train_seed = task["train_seed"]
    eval_seed = task["eval_seed"]
    episodes = task["episodes"]
    eval_episodes = task["eval_episodes"]
    log_every = task["log_every"]
    device = task["device"]
    natural = task["natural"]
    output_dir = Path(task["output_dir"])

    print(
        f"Training {model_name} (seed={train_seed}, episodes={episodes:,})...",
        flush=True,
    )
    train_env = make_environment(
        card_info=card_info,
        enable_bet_step=bet_step,
        natural=natural,
        seed=train_seed,
    )
    config = DQNConfigM2(
        episodes=episodes,
        seed=train_seed,
        log_every=log_every,
    )
    started = time.perf_counter()
    agent, history = train(train_env, config, device=device)
    train_seconds = time.perf_counter() - started
    environment = describe_environment(train_env)
    train_env.close()

    checkpoint = output_dir / model_name / f"seed_{train_seed}.pt"
    agent.save(
        checkpoint,
        {
            "model": model_name,
            "training": config_dict(config),
            "environment": environment,
            "training_seconds": train_seconds,
        },
    )
    _write_rows(
        checkpoint.parent / f"seed_{train_seed}_history.csv",
        history,
    )
    history_rows = [
        {"model": model_name, "training_seed": train_seed, **row}
        for row in history
    ]

    eval_env = make_environment(
        card_info=card_info,
        enable_bet_step=bet_step,
        natural=natural,
        seed=eval_seed,
    )
    evaluation = evaluate_dqn(
        eval_env,
        agent,
        episodes=eval_episodes,
        seed=eval_seed,
    )
    eval_env.close()
    run_entry = {
        "model": model_name,
        "card_info": card_info,
        "learned_bet_sizing": bet_step,
        "environment": environment,
        "enable_bet_step": bet_step,
        "training_seed": train_seed,
        "evaluation_seed": eval_seed,
        "checkpoint": str(checkpoint),
        "training_seconds": train_seconds,
        "evaluation": evaluation,
    }
    print(
        f"Done {model_name} (seed={train_seed}): "
        f"reward={evaluation['average_reward']:+.4f} "
        f"bet={evaluation['average_bet']:.2f} "
        f"double={evaluation['double_rate']:.3f} "
        f"({train_seconds:.1f}s)",
        flush=True,
    )
    return run_entry, history_rows


def _run_q_task(task: dict) -> dict:
    """Train and evaluate a single Q-learning none-info baseline configuration."""
    train_seed = task["train_seed"]
    eval_seed = task["eval_seed"]
    episodes = task["episodes"]
    eval_episodes = task["eval_episodes"]
    log_every = task["log_every"]
    q_alpha = task["q_alpha"]
    q_epsilon = task["q_epsilon"]
    natural = task["natural"]
    output_dir = Path(task["output_dir"])

    print(
        f"Training q_learning_none_fixed_bet (seed={train_seed}, "
        f"episodes={episodes:,})...",
        flush=True,
    )
    q_env = make_environment(card_info="none", enable_bet_step=False, natural=natural, seed=train_seed)
    q_config = QLearningConfigM2(
        episodes=episodes,
        alpha=q_alpha,
        epsilon=q_epsilon,
        seed=train_seed,
        log_every=log_every,
    )
    q_started = time.perf_counter()
    q_agent, _ = train_q(q_env, q_config)
    q_seconds = time.perf_counter() - q_started
    q_environment = describe_environment(q_env)
    q_checkpoint = output_dir / "q_learning_none_fixed_bet" / f"seed_{train_seed}.npz"
    q_agent.save(
        q_checkpoint,
        {
            "model": "q_learning_none_fixed_bet",
            "training": {
                "episodes": q_config.episodes,
                "alpha": q_config.alpha,
                "epsilon": q_config.epsilon,
                "gamma": q_config.gamma,
                "seed": q_config.seed,
                "log_every": q_config.log_every,
            },
            "environment": q_environment,
            "training_seconds": q_seconds,
        },
    )
    q_env.close()

    q_eval_env = make_environment(
        card_info="none",
        enable_bet_step=False,
        natural=natural,
        seed=eval_seed,
    )
    q_evaluation = evaluate_q(
        q_eval_env,
        lambda state, legal, rng: q_agent.best_action(state, legal),
        episodes=eval_episodes,
        seed=eval_seed,
    )
    q_eval_env.close()
    print(
        f"Done q_learning_none_fixed_bet (seed={train_seed}): "
        f"reward={q_evaluation['average_reward']:+.4f} "
        f"double={q_evaluation['double_rate']:.3f}",
        flush=True,
    )
    return {
        "model": "q_learning_none_fixed_bet",
        "card_info": "none",
        "learned_bet_sizing": False,
        "training_seed": train_seed,
        "evaluation_seed": eval_seed,
        "checkpoint": str(q_checkpoint),
        "training_seconds": q_seconds,
        "evaluation": q_evaluation,
    }


def _execute_task(task: dict) -> tuple[dict, list[dict]]:
    if task["kind"] == "dqn":
        return _run_dqn_task(task)
    return _run_q_task(task), []


def run_comparison(args: argparse.Namespace) -> dict:
    natural = getattr(args, "natural", False)  # 3:2 blackjack payout
    jobs = getattr(args, "jobs", 1)
    if jobs < 1:
        raise ValueError("--jobs must be a positive integer.")
    if args.device == "cuda" and jobs != 1:
        raise ValueError("Use --jobs 1 for CUDA runs.")
    if len(args.train_seeds) != len(args.eval_seeds):
        raise ValueError("--train-seeds and --eval-seeds must contain the same number of seeds.")

    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    selected_models = getattr(args, "models", None)
    model_specs = [
        spec for spec in MODEL_SPECS
        if selected_models is None or spec[0] in selected_models
    ]
    if not model_specs:
        raise ValueError("Select at least one supported DQN model.")
    if selected_models is not None and len(model_specs) != len(selected_models):
        raise ValueError("One or more selected DQN models are unsupported.")
    skip_q = getattr(args, "skip_q", False)
    training_config = {
        "dqn": {
            "episodes": args.episodes,
            "log_every": args.log_every,
            "gamma": DQNConfigM2.gamma,
            "learning_rate": DQNConfigM2.learning_rate,
            "batch_size": DQNConfigM2.batch_size,
            "replay_capacity": DQNConfigM2.replay_capacity,
            "learning_starts": DQNConfigM2.learning_starts,
            "train_every": DQNConfigM2.train_every,
            "target_update": DQNConfigM2.target_update,
            "epsilon_start": DQNConfigM2.epsilon_start,
            "epsilon_end": DQNConfigM2.epsilon_end,
            "epsilon_decay_steps": DQNConfigM2.epsilon_decay_steps,
        },
        "environment": {
            "num_decks": 6,
            "reshuffle_every_hand": False,
            "penetration": 0.25,
            "sab": True,
            "natural": natural,
            "allow_double": True,
        },
        "training_seeds": args.train_seeds,
        "evaluation_seeds": args.eval_seeds,
        "evaluation_hands_per_run": args.eval_episodes,
        "selected_models": [spec[0] for spec in model_specs],
        "device": args.device,
        "jobs": jobs,
        "q_baseline_trained": not skip_q,
        "q_learning": {
            "alpha": args.q_alpha,
            "epsilon": args.q_epsilon,
        },
    }
    save_json(output_dir / "dqn_m2_training_config.json", training_config)

    tasks: list[dict] = []
    for train_seed, eval_seed in zip(args.train_seeds, args.eval_seeds):
        for model_name, card_info, bet_step in model_specs:
            tasks.append({
                "kind": "dqn",
                "model_name": model_name,
                "card_info": card_info,
                "bet_step": bet_step,
                "train_seed": train_seed,
                "eval_seed": eval_seed,
                "episodes": args.episodes,
                "eval_episodes": args.eval_episodes,
                "log_every": args.log_every,
                "device": args.device,
                "natural": natural,
                "output_dir": str(output_dir),
            })
        if not skip_q:
            tasks.append({
                "kind": "q",
                "train_seed": train_seed,
                "eval_seed": eval_seed,
                "episodes": args.episodes,
                "eval_episodes": args.eval_episodes,
                "log_every": args.log_every,
                "q_alpha": args.q_alpha,
                "q_epsilon": args.q_epsilon,
                "natural": natural,
                "output_dir": str(output_dir),
            })

    if jobs == 1:
        results_list = [_execute_task(task) for task in tasks]
    else:
        max_workers = min(jobs, len(tasks))
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            results_list = list(pool.map(_execute_task, tasks))

    runs: list[dict] = []
    all_history_rows: list[dict] = []
    for run_entry, history_rows in results_list:
        runs.append(run_entry)
        all_history_rows.extend(history_rows)

    report = {
        "settings": training_config,
        "comparison_scope": (
            "Q-learning comparison is limited to card_info='none' with fixed one-unit bets. "
            "DQN learned-bet results are reported separately and are not an apples-to-apples "
            "bet-sizing comparison with the existing Q implementation."
        ),
        "summary": _summarize_runs(runs),
        "runs": runs,
    }
    _write_rows(output_dir / "dqn_m2_training_history.csv", all_history_rows)
    save_json(output_dir / "dqn_m2_comparison.json", report)
    print("\nMean average reward +/- 95% CI across training seeds:")
    for model, row in report["summary"].items():
        ci95 = row["ci95_across_training_seeds"]
        ci_text = f"{ci95:.4f}" if ci95 is not None else "n/a (one seed)"
        print(
            f"{model:28s} {row['mean_average_reward']:+.4f} "
            f"+/- {ci_text}",
            flush=True,
        )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and compare Milestone 2 DQN and tabular Q-learning agents."
    )
    parser.add_argument("--episodes", type=int, default=1_000_000)
    parser.add_argument("--eval-episodes", type=int, default=100_000)
    parser.add_argument("--train-seeds", type=int, nargs="+", default=DEFAULT_TRAIN_SEEDS)
    parser.add_argument("--eval-seeds", type=int, nargs="+", default=DEFAULT_EVAL_SEEDS)
    parser.add_argument("--log-every", type=int, default=50_000)
    parser.add_argument("--q-alpha", type=float, default=0.005)
    parser.add_argument("--q-epsilon", type=float, default=0.1)
    parser.add_argument("--models", nargs="+", choices=[spec[0] for spec in MODEL_SPECS])
    parser.add_argument("--skip-q", action="store_true",
                        help="Do not retrain the Q baseline; use existing Milestone 2 results.")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--jobs", type=int, default=1,
                        help="Number of parallel worker processes for training runs.")
    parser.add_argument("--natural", action="store_true",
                        help="Pay 3:2 (1.5x) for a natural blackjack instead of 1:1.")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    if args.output_dir is None:
        args.output_dir = Path("results/dqn_m2_natural" if args.natural else "results/dqn_m2")
    run_comparison(args)


if __name__ == "__main__":
    main()
