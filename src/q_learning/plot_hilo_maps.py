"""Draw the Hi-Lo Q-learning strategy as one map per count (-3, 0 and +3)."""
import argparse
from pathlib import Path

from src.q_learning.plot_q_learning_m2 import plot_policy_map

RUN = Path("results/q_learning_m2/q_learning_m2_hilo")
OUT = Path("results/q_learning_m2/q_learning_m2_hilo/figures")

parser = argparse.ArgumentParser(description="Hi-Lo strategy maps at counts -3, 0 and +3.")
parser.add_argument("--run-dir", type=Path, default=RUN, help="folder holding the Hi-Lo q_learning_m2.npz")
parser.add_argument("--out-dir", type=Path, default=OUT, help="where to save the maps")
args = parser.parse_args()

for count in (-3, 0, 3):
    print("Saved:", plot_policy_map(args.run_dir, args.out_dir, count=count))
