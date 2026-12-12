from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np

from src.baseline_policies import basic_strategy_policy, dealer_mimic_policy, random_policy
from src.q_learning.q_learning_m2 import DOUBLE, QLearningAgentM2, QLearningConfigM2, to_state, train
from src.simulator import make_environment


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
    }


def hit_stand_only(policy):
    # The old baselines only understand (total, dealer card, usable ace), so hide the count from them.
    return lambda state, legal, rng: policy(state[:3], rng)


def evaluate(env, policy, episodes: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    wins = losses = ties = doubles = 0
    total = total_sq = 0.0

    for i in range(episodes):
        obs, info = env.reset(seed=seed if i == 0 else None)
        state = to_state(obs)
        legal = info["legal_actions"]
        done = False
        reward = 0.0

        while not done:
            action = policy(state, legal, rng)
            obs, reward, terminated, truncated, info = env.step(action)
            state = to_state(obs)
            legal = info["legal_actions"]
            done = terminated or truncated
            doubles += int(action == DOUBLE)

        wins += int(reward > 0)
        losses += int(reward < 0)
        ties += int(reward == 0)
        total += reward
        total_sq += reward * reward

    mean = total / episodes
    variance = max(0.0, total_sq / episodes - mean * mean)
    return {
        "episodes": episodes, "seed": seed,
        "wins": wins, "losses": losses, "ties": ties,
        "win_rate": wins / episodes, "loss_rate": losses / episodes,
        "tie_rate": ties / episodes, "double_rate": doubles / episodes,
        "average_reward": mean,
        "ci95": 1.96 * (variance / episodes) ** 0.5,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and test the Milestone 2 Q-learning agent (stand/hit/double).")
    parser.add_argument("--episodes", type=int, default=3_000_000)
    parser.add_argument("--alpha", type=float, default=0.005)
    parser.add_argument("--epsilon", type=float, default=0.1)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=100_000)
    parser.add_argument("--eval-episodes", type=int, default=200_000)
    parser.add_argument("--eval-seed", type=int, default=2026)
    parser.add_argument("--card-info", choices=["none", "hilo"], default="none")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--no-sab", dest="sab", action="store_false",
                        help="Turn OFF SAB natural rules (they are ON by default)")
    parser.add_argument("--natural", action="store_true",
                        help="Pay 3:2 (1.5x) for a natural blackjack instead of 1:1")
    args = parser.parse_args()
    if args.output_dir is None and args.natural:
        args.output_dir = Path(f"results/q_learning_m2_natural/{args.card_info}")
    elif args.output_dir is None:
        args.output_dir = Path("results/q_learning_m2/q_learning_m2" if args.card_info == "none" else "results/q_learning_m2/q_learning_m2_hilo")

    config = QLearningConfigM2(
        args.episodes, args.alpha, args.epsilon, args.gamma, args.seed, args.log_every,
    )
    env = make_environment(card_info=args.card_info, sab=args.sab, natural=args.natural, seed=args.seed)
    print(f"Training Q-learning (stand/hit/double, card info: {args.card_info}) for {config.episodes:,} hands...", flush=True)
    start = time.perf_counter()
    agent, history = train(env, config)
    training_seconds = time.perf_counter() - start
    metadata = {
        "algorithm": f"Q-learning (off-policy TD control), stand/hit/double, card info: {args.card_info}",
        "training": asdict(config),
        "environment": describe_environment(env),
        "training_seconds": training_seconds,
    }
    env.close()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    agent.save(args.output_dir / "q_learning_m2.npz", metadata)
    (args.output_dir / "q_learning_m2_training_config.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8",
    )
    with (args.output_dir / "q_learning_m2_training_history.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)

    policies = {
        "random": hit_stand_only(random_policy),
        "dealer_mimic": hit_stand_only(dealer_mimic_policy),
        "basic_strategy_no_double": hit_stand_only(basic_strategy_policy),
        "basic_strategy": lambda state, legal, rng: basic_strategy_policy(state[:3], rng=rng, legal=legal),
        "q_learning_m2": lambda state, legal, rng: agent.best_action(state, legal),
    }
    results = {}
    for name, policy in policies.items():
        eval_env = make_environment(card_info=args.card_info, sab=args.sab, natural=args.natural, seed=args.eval_seed)
        results[name] = evaluate(eval_env, policy, args.eval_episodes, args.eval_seed)
        eval_env.close()
        row = results[name]
        print(
            f"{name:26s} win={row['win_rate']:.4f} loss={row['loss_rate']:.4f} "
            f"tie={row['tie_rate']:.4f} double={row['double_rate']:.4f} "
            f"reward={row['average_reward']:+.4f} +/-{row['ci95']:.4f}", flush=True,
        )

    report = {
        "training_metadata": metadata,
        "evaluation": {
            "episodes_per_policy": args.eval_episodes,
            "seed": args.eval_seed,
            "q_epsilon": 0.0,
            "note": "Single-seed preliminary results. ci95 only reflects luck in the test hands. "
                    "basic_strategy includes doubling for a fair comparison against q_learning_m2; "
                    "basic_strategy_no_double is hit/stand only.",
        },
        "policies": results,
    }
    (args.output_dir / "q_learning_m2_results.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8",
    )


if __name__ == "__main__":
    main()
