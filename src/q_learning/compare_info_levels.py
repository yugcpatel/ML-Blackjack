"""Compare the 'none' and 'hilo' information levels side by side."""
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

NONE_DIR = Path("results/q_learning_m2")
HILO_DIR = Path("results/q_learning_m2/q_learning_m2_hilo")
OUT_DIR = Path("results/q_learning_m2/figures")


def run_folders(base):
    # the main run (seed 42) plus seed1, seed2, seed3 inside it
    folders = [base] + [base / f"seed{i}" for i in (1, 2, 3)]
    return [f for f in folders if (f / "q_learning_m2_results.json").exists()]


def load_history(folder):
    with (folder / "q_learning_m2_training_history.csv").open() as f:
        rows = list(csv.DictReader(f))
    episodes = np.array([int(r["episode"]) for r in rows])
    reward = np.array([float(r["average_reward"]) for r in rows])
    double = np.array([float(r["double_rate"]) for r in rows])
    return episodes, reward, double


def load_test(folder):
    report = json.loads((folder / "q_learning_m2_results.json").read_text())
    # the agent's row is the one whose name starts with "q_learning"
    name = [k for k in report["policies"] if k.startswith("q_learning")][0]
    row = report["policies"][name]
    return row["average_reward"], row["double_rate"]


def summarize(base):
    folders = run_folders(base)
    histories = [load_history(f) for f in folders]
    tests = [load_test(f) for f in folders]
    return {
        "seeds": len(folders),
        "episodes": histories[0][0],
        "train_reward": np.mean([h[1] for h in histories], axis=0),
        "test_reward": np.mean([t[0] for t in tests]),
        "test_double": np.mean([t[1] for t in tests]),
        "test_each": [t[0] for t in tests],
    }


def main():
    results = {"none": summarize(NONE_DIR), "hilo": summarize(HILO_DIR)}
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. the table
    print(f"{'level':6s} {'seeds':>5s} {'test reward':>12s} {'double rate':>12s} "
          f"{'train@100k':>11s} {'train@500k':>11s} {'train@end':>10s}")
    for name, r in results.items():
        eps, tr = r["episodes"], r["train_reward"]
        at = lambda n: tr[np.searchsorted(eps, n)]
        print(f"{name:6s} {r['seeds']:5d} {r['test_reward']:12.4f} {r['test_double']:12.4f} "
              f"{at(100_000):11.4f} {at(500_000):11.4f} {tr[-1]:10.4f}")

    # 2. the picture: both learning curves, averaged over seeds
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = {"none": "tab:blue", "hilo": "tab:orange"}
    for name, r in results.items():
        ax.plot(r["episodes"] / 1e6, r["train_reward"], color=colors[name],
                label=f"{name} (training, {r['seeds']}-seed average)")
        ax.axhline(r["test_reward"], color=colors[name], linestyle="--",
                   label=f"{name} (test score {r['test_reward']:.4f})")
    ax.set_xlabel("Training hands (millions)")
    ax.set_ylabel("Average reward per hand")
    ax.set_title("Q-learning with double: no card info vs Hi-Lo")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "compare_info_levels.png", dpi=150)
    print("saved", OUT_DIR / "compare_info_levels.png")


if __name__ == "__main__":
    main()
    