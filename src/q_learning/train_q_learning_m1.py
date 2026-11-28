from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np

from src.baseline_policies import basic_strategy_policy, dealer_mimic_policy, random_policy
from src.q_learning.q_learning_m1 import QLearningAgent, QLearningConfig, train
from src.simulator import BlackjackEnv


def make_environment(*, sab: bool = True) -> BlackjackEnv:
    """Build the game. This is the one place where the rules are chosen."""
    return BlackjackEnv(num_decks=1, reshuffle_every_hand=True, infinite_deck=False, sab=sab, natural=False)

def evaluate(env, policy, episodes: int, seed: int) -> dict:
    """Play `episodes` hands with a fixed player (nothing is learned) and count the results.
 
    `policy` can be any player: random, dealer-mimic, basic strategy, or the
    trained agent's greedy_policy. Each one is called as policy(state, rng).
    """
    rng = np.random.default_rng(seed)
    wins = losses = ties = 0
    total_reward = 0.0

    for i in range(episodes):
        # Only the first hand is seeded, so the run is repeatable
        state, _ = env.reset(seed=seed if i == 0 else None)
        state = (int(state[0]), int(state[1]), int(state[2]))
        done = False
        reward = 0.0
        # Play one hand to the end
        while not done:
            action = policy(state, rng)
            state, reward, terminated, truncated, _ = env.step(action)
            state = (int(state[0]), int(state[1]), int(state[2]))
            done = terminated or truncated
   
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
    # Parse command-line arguments (default values will be used if not provided)
    parser = argparse.ArgumentParser(description="Train and evaluate a Blackjack Q-learning agent.")
    parser.add_argument("--episodes", type=int, default=1000_000)
    parser.add_argument("--alpha", type=float, default=0.005)
    parser.add_argument("--epsilon", type=float, default=0.1)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=50_000)
    parser.add_argument("--eval-episodes", type=int, default=200_000)
    parser.add_argument("--eval-seed", type=int, default=2026)
    parser.add_argument("--output-dir", type=Path, default=Path("results/q_learning_m1"))
    parser.add_argument("--no-sab", dest="sab", action="store_false", help="Turn OFF SAB natural rules (they are ON by default)")
    args = parser.parse_args()

    # Train the Q-Learning agent with the specified configuration
    config = QLearningConfig(
        args.episodes, args.alpha, args.epsilon, args.gamma, args.seed, args.log_every,
    )
    env = make_environment(sab=args.sab)
    print(f"Training Q-learning for {config.episodes:,} hands...", flush=True)
    start = time.perf_counter()
    agent, history = train(env, config)
    env.close()
    training_seconds = time.perf_counter() - start

    # Save the trained agent and training metadata
    metadata = {
        "algorithm": "Q-learning (off-policy TD control)",
        "training": asdict(config),
        "environment": {
            "class": "BlackjackEnv", "num_decks": 1, "reshuffle_every_hand": True,
            "infinite_deck": False, "natural": False, "sab": args.sab, "dealer": "S17",
        },
        "training_seconds": training_seconds,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    agent.save(args.output_dir / "q_learning.npz", metadata)
    (args.output_dir / "q_learning_training_config.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8",
    )
    with (args.output_dir / "q_learning_training_history.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)

    # Evaluate the trained agent against baseline policies
    policies = {
        "random": random_policy,
        "dealer_mimic": dealer_mimic_policy,
        "basic_strategy": basic_strategy_policy,
        "q_learning": agent.greedy_policy,
    }
    results = {}
    for name, policy in policies.items():
        eval_env = make_environment(sab=args.sab)
        results[name] = evaluate(eval_env, policy, args.eval_episodes, args.eval_seed)
        eval_env.close()
        row = results[name]
        print(
            f"{name:16s} win={row['win_rate']:.4f} loss={row['loss_rate']:.4f} "
            f"tie={row['tie_rate']:.4f} reward={row['average_reward']:.4f}", flush=True,
        )

    # Save the evaluation results along with training metadata
    report = {
        "training_metadata": metadata,
        "evaluation": {
            "episodes_per_policy": args.eval_episodes,
            "seed": args.eval_seed,
            "q_epsilon": 0.0,
            "note": "Single-seed preliminary results.",
        },
        "policies": results,
    }
    (args.output_dir / "q_learning_preliminary_results.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8",
    )


if __name__ == "__main__":
    main()

    