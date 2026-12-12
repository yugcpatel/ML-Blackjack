"""
src/validation/validator.py
===========================
Validation runner comparing custom BlackjackEnv against gymnasium.make("Blackjack-v1")
across 5 random seeds x 100,000 hands = 500,000 hands per condition.
"""

from __future__ import annotations

import sys
import os

# Ensure project root is in sys.path so 'src' imports always resolve
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import argparse
import csv
import time
from collections import defaultdict
from pathlib import Path
import numpy as np

# Safe console reconfigure
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import gymnasium as gym
from src.simulator.env import BlackjackEnv
from src.simulator.rules import hand_value
from src.baseline_policies import random_policy, dealer_mimic_policy

# Default configuration
SEEDS = [42, 101, 2026, 777, 999]
HANDS_PER_SEED = 100_000
TOTAL_HANDS = HANDS_PER_SEED * len(SEEDS)
Z_95 = 1.96

POLICIES = ["random", "dealer_mimic"]
POLICY_LABELS = {
    "random": "Random (50/50)",
    "dealer_mimic": "Dealer-Mimic (HIT<17)",
}

ENV_KEYS = ["gym_bj", "custom_infinite", "custom_1deck"]
ENV_LABELS = {
    "gym_bj":          "Gymnasium Blackjack-v1",
    "custom_infinite": "Custom (Infinite Deck)",
    "custom_1deck":    "Custom (1-Deck Reshuffle)",
}


def make_env(env_key: str, seed: int):
    """Instantiate a target environment seeded for reproducibility."""
    if env_key == "gym_bj":
        env = gym.make("Blackjack-v1", natural=False, sab=True).unwrapped
        env.reset(seed=seed)
        return env
    elif env_key == "custom_infinite":
        return BlackjackEnv(infinite_deck=True, sab=True, seed=seed)
    else:  # custom_1deck
        return BlackjackEnv(num_decks=1, reshuffle_every_hand=True,
                            infinite_deck=False, sab=True, seed=seed)


def evaluate_seed(env_key: str, policy: str, seed: int, n_hands: int) -> dict:
    """Run `n_hands` hands for a single environment and seed."""
    env = make_env(env_key, seed)
    policy_rng = np.random.default_rng(seed + 10_000)

    rewards = []
    wins = losses = pushes = busts = usable_aces_initial = 0

    for _ in range(n_hands):
        obs, _ = env.reset()
        pt, duc, ua = obs
        if ua == 1:
            usable_aces_initial += 1

        done = False
        episode_reward = 0.0
        player_busted = False

        while not done:
            if policy == "random":
                action = random_policy(obs, policy_rng)
            else:
                action = dealer_mimic_policy(obs)

            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            if done:
                episode_reward = reward
                if reward == -1.0 and obs[0] > 21:
                    player_busted = True

        rewards.append(episode_reward)
        if episode_reward == 1.0:
            wins += 1
        elif episode_reward == -1.0:
            losses += 1
        else:
            pushes += 1

        if player_busted:
            busts += 1

    if hasattr(env, "close"):
        env.close()

    n = len(rewards)
    return {
        "avg_reward": float(np.mean(rewards)),
        "win_rate": wins / n,
        "loss_rate": losses / n,
        "push_rate": pushes / n,
        "bust_rate": busts / n,
        "usable_ace_rate": usable_aces_initial / n,
        "rewards_raw": rewards,
    }


def evaluate_all(env_key: str, policy: str, seeds: list[int], n_hands: int) -> dict:
    """Aggregate evaluation statistics across all seeds with 95% confidence intervals."""
    metric_keys = ["avg_reward", "win_rate", "loss_rate", "push_rate", "bust_rate", "usable_ace_rate"]
    seed_results = defaultdict(list)

    print(f"    Evaluating {ENV_LABELS[env_key]} | {POLICY_LABELS[policy]} ...", end="", flush=True)
    t0 = time.time()

    for s in seeds:
        res = evaluate_seed(env_key, policy, s, n_hands)
        for k in metric_keys:
            seed_results[k].append(res[k])
        print(".", end="", flush=True)

    elapsed = time.time() - t0
    print(f" done ({elapsed:.1f}s)")

    aggregated = {}
    for k in metric_keys:
        vals = np.array(seed_results[k])
        mean = float(np.mean(vals))
        std = float(np.std(vals, ddof=1))
        ci = Z_95 * std / np.sqrt(len(vals))
        aggregated[k] = {"mean": mean, "std": std, "ci95": ci, "per_seed": list(seed_results[k])}

    return aggregated


def format_table(results: dict, hands_per_seed: int = HANDS_PER_SEED) -> str:
    """Render markdown comparison table from evaluation results dictionary."""
    lines = []
    for policy in POLICIES:
        lines.append(f"\n### Policy: {POLICY_LABELS[policy]}")
        lines.append(f"*{len(SEEDS)} seeds x {hands_per_seed:,} hands = {hands_per_seed * len(SEEDS):,} total hands per environment*\n")
        lines.append("| Environment | Avg Reward (+/-95% CI) | Win % | Loss % | Push % | Bust % | Usable Ace % |")
        lines.append("|---|---|---|---|---|---|---|")

        for env_key in ENV_KEYS:
            r = results[(env_key, policy)]
            ar = r["avg_reward"]
            wr = r["win_rate"]
            lr = r["loss_rate"]
            pr = r["push_rate"]
            br = r["bust_rate"]
            ua = r["usable_ace_rate"]

            lines.append(
                f"| {ENV_LABELS[env_key]} "
                f"| {ar['mean']:+.4f} +/- {ar['ci95']:.4f} "
                f"| {wr['mean']*100:.2f}+/-{wr['ci95']*100:.2f} "
                f"| {lr['mean']*100:.2f}+/-{lr['ci95']*100:.2f} "
                f"| {pr['mean']*100:.2f}+/-{pr['ci95']*100:.2f} "
                f"| {br['mean']*100:.2f}+/-{br['ci95']*100:.2f} "
                f"| {ua['mean']*100:.2f}+/-{ua['ci95']*100:.2f} |"
            )
    return "\n".join(lines)


def parity_lines(results: dict) -> list[str]:
    """One line per policy: how far our infinite-deck simulator is from Gymnasium."""
    lines = []
    for policy in POLICIES:
        ours = results[("custom_infinite", policy)]["avg_reward"]
        gym_ = results[("gym_bj", policy)]["avg_reward"]
        diff = ours["mean"] - gym_["mean"]
        margin = Z_95 * float(np.sqrt((ours["std"] ** 2 + gym_["std"] ** 2) / len(SEEDS)))
        verdict = "within" if abs(diff) <= margin else "outside"
        lines.append(
            f"- {POLICY_LABELS[policy]}: custom infinite deck minus Gymnasium = {diff:+.5f} "
            f"reward per hand (95% margin +/-{margin:.5f}, {verdict} the margin)"
        )
    return lines


def save_results(results: dict, output_dir: Path, hands_per_seed: int = HANDS_PER_SEED) -> None:
    """Save the comparison as a CSV (one row per environment and policy) and a markdown table."""
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics = ["avg_reward", "win_rate", "loss_rate", "push_rate", "bust_rate", "usable_ace_rate"]
    with (output_dir / "gymnasium_check.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["policy", "environment", "seeds", "hands_per_seed"]
                        + [f"{m}{suffix}" for m in metrics for suffix in ("", "_ci95")])
        for policy in POLICIES:
            for env_key in ENV_KEYS:
                r = results[(env_key, policy)]
                writer.writerow([POLICY_LABELS[policy], ENV_LABELS[env_key], len(SEEDS), hands_per_seed]
                                + [f"{r[m][key]:.6f}" for m in metrics for key in ("mean", "ci95")])
    report = [
        "# Simulator check against Gymnasium Blackjack-v1",
        "",
        "Generated by `python -m src.validation.validator`. Same rules in all three games: "
        "dealer stands on 17, Sutton & Barto naturals (`sab=True`), hit or stand only.",
        "",
        "## Difference from Gymnasium",
        "",
        *parity_lines(results),
        format_table(results, hands_per_seed),
        "",
    ]
    (output_dir / "gymnasium_check.md").write_text("\n".join(report), encoding="utf-8")
    print(f"\nSaved {output_dir / 'gymnasium_check.csv'} and {output_dir / 'gymnasium_check.md'}")


def run_validation(hands_per_seed: int = HANDS_PER_SEED, output_dir: Path | None = None) -> dict:
    """Run the validation, print the comparison table, and save it when output_dir is given."""
    print("=" * 70)
    print("  BLACKJACK SIMULATOR VALIDATION")
    print("=" * 70)
    print(f"  Seeds: {SEEDS}")
    print(f"  Hands per seed: {hands_per_seed:,}")
    print(f"  Total hands per condition: {hands_per_seed * len(SEEDS):,}\n")

    results = {}
    for policy in POLICIES:
        print(f"\n[Policy: {POLICY_LABELS[policy]}]")
        for env_key in ENV_KEYS:
            agg = evaluate_all(env_key, policy, SEEDS, hands_per_seed)
            results[(env_key, policy)] = agg

    table_md = format_table(results, hands_per_seed)
    print("\n" + "=" * 70)
    print("  VALIDATION TABLE")
    print("=" * 70)
    print(table_md)
    print()
    print("\n".join(parity_lines(results)))

    if output_dir is not None:
        save_results(results, output_dir, hands_per_seed)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare our simulator with Gymnasium Blackjack-v1.")
    parser.add_argument("--hands-per-seed", type=int, default=HANDS_PER_SEED)
    parser.add_argument("--output-dir", type=Path, default=Path("results/validation"))
    args = parser.parse_args()
    run_validation(args.hands_per_seed, args.output_dir)

