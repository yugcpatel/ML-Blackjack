from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
import platform
import time

import numpy as np

from src.baseline_policies import Policy, basic_strategy_policy, dealer_mimic_policy, random_policy
from src.monte_carlo import MonteCarloAgent, TrainingConfig, generate_episode, train
from src.simulator import BlackjackEnv


def environment_settings() -> dict:
    """Rules shared with the Q-learning benchmark; also saved with every run."""
    return {
        "class": "BlackjackEnv", "num_decks": 1, "reshuffle_every_hand": True,
        "infinite_deck": False, "natural": False, "sab": True, "dealer": "S17",
    }


def make_environment() -> BlackjackEnv:
    return BlackjackEnv(
        num_decks=1, reshuffle_every_hand=True, infinite_deck=False,
        sab=True, natural=False,
    )


def preliminary_results(
    env, policy: Policy, episodes: int, seed: int,
) -> dict:
    """Count outcomes by reward sign; pass a greedy policy to disable exploration."""
    if episodes <= 0 or seed < 0:
        raise ValueError("episodes must be positive and seed must be nonnegative")
    rng = np.random.default_rng(seed)
    wins = losses = ties = 0
    total_reward = 0.0
    for index in range(episodes):
        episode = generate_episode(env, policy, rng, seed=seed if index == 0 else None)
        reward = sum(step[2] for step in episode)
        wins += int(reward > 0)
        losses += int(reward < 0)
        ties += int(reward == 0)
        total_reward += reward
    return {
        "episodes": episodes, "seed": seed,
        "wins": wins, "losses": losses, "ties": ties,
        "win_rate": wins / episodes, "loss_rate": losses / episodes,
        "tie_rate": ties / episodes, "average_reward": total_reward / episodes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate a Blackjack Monte Carlo policy.")
    parser.add_argument("--episodes", type=int, default=1_000_000)
    parser.add_argument("--epsilon", type=float, default=0.1)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=50_000)
    parser.add_argument("--eval-episodes", type=int, default=200_000)
    parser.add_argument("--eval-seed", type=int, default=2026)
    parser.add_argument("--output-dir", type=Path, default=Path("results/monte_carlo_m1"))
    parser.add_argument(
        "--evaluate-only", type=Path, metavar="AGENT.npz",
        help="Evaluate a saved agent trained with the same simulator rules",
    )
    args = parser.parse_args()
    if args.eval_episodes <= 0 or args.eval_seed < 0:
        parser.error("eval-episodes must be positive and eval-seed nonnegative")

    if args.evaluate_only:
        agent, metadata = MonteCarloAgent.load(args.evaluate_only)
        saved_environment = metadata.get("environment", {})
        if any(
            saved_environment.get(key) != value for key, value in environment_settings().items()
        ):
            parser.error(
                "Checkpoint rules do not match the custom single-deck reshuffle simulator. "
                "Retrain with python -m src.monte_carlo.train_monte_carlo_m1 before comparing results."
            )
    else:
        try:
            config = TrainingConfig(
                args.episodes, args.epsilon, args.gamma, args.seed, args.log_every,
            )
        except ValueError as error:
            parser.error(str(error))
        env = make_environment()
        start = time.perf_counter()
        print(f"Training first-visit MC for {config.episodes:,} hands...", flush=True)
        try:
            agent, history = train(env, config)
        finally:
            env.close()
        metadata = {
            "algorithm": "on-policy first-visit Monte Carlo control",
            "training": asdict(config),
            "environment": environment_settings(),
            "versions": {
                "python": platform.python_version(),
                "numpy": np.__version__,
            },
            "training_seconds": time.perf_counter() - start,
            "tie_breaking": "stand on exact Q-value ties",
        }
        args.output_dir.mkdir(parents=True, exist_ok=True)
        agent.save(args.output_dir / "monte_carlo.npz", metadata)
        (args.output_dir / "training_config.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8",
        )
        with (args.output_dir / "training_history.csv").open("w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=list(history[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(history)

    policies = {
        "random": random_policy, "dealer_mimic": dealer_mimic_policy,
        "basic_strategy": basic_strategy_policy, "monte_carlo": agent.greedy_policy,
    }
    results = {}
    for name, policy in policies.items():
        env = make_environment()
        try:
            results[name] = preliminary_results(env, policy, args.eval_episodes, args.eval_seed)
        finally:
            env.close()
        row = results[name]
        print(
            f"{name:16s} win={row['win_rate']:.4f} loss={row['loss_rate']:.4f} "
            f"tie={row['tie_rate']:.4f} reward={row['average_reward']:.4f}", flush=True,
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "training_metadata": metadata,
        "evaluation": {
            "episodes_per_policy": args.eval_episodes, "seed": args.eval_seed,
            "mc_epsilon": 0.0,
            "note": "Single-seed preliminary results; no claim of statistical superiority. "
                    "Same initial seed does not guarantee paired hands across policies.",
        },
        "policies": results,
    }
    (args.output_dir / "preliminary_results.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8",
    )


if __name__ == "__main__":
    main()
