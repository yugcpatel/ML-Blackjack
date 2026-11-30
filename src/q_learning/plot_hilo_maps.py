from pathlib import Path

from src.q_learning.plot_q_learning_m2 import plot_policy_map

RUN = Path("results/q_learning_m2/q_learning_m2_hilo")
OUT = Path("results/q_learning_m2/q_learning_m2_hilo/figures")

for count in (-3, 0, 3):
    print("Saved:", plot_policy_map(RUN, OUT, count=count))
    