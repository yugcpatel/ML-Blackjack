import sys
import numpy as np
from src.q_learning.q_learning_m2 import QLearningAgentM2, to_state
from src.simulator import make_environment

# Usage: python -m src.q_learning.result_by_count <agent .npz file> [--natural]
play_file = sys.argv[1]
natural = "--natural" in sys.argv          # pay 3:2 for a natural blackjack
agent, _ = QLearningAgentM2.load(play_file)
uses_count = agent.q_table.ndim == 5        # Hi-Lo table has 5 dimensions, none has 4
env = make_environment(card_info="hilo", enable_bet_step=True, natural=natural, seed=777)

def choose_move(state, legal):
    if uses_count:
        return agent.best_action(state, legal)
    return agent.best_action(state[:3], legal)      # none agent: ignore the count

N = 600_000
total = np.zeros(13); square = np.zeros(13); hands = np.zeros(13)
for i in range(N):
    obs, info = env.reset(seed=777 if i == 0 else None)
    count = to_state(obs)[3]
    obs, _, _, _, info = env.step(1)
    state, legal, done = to_state(obs), info["legal_actions"], False
    while not done:
        obs, reward, terminated, truncated, info = env.step(choose_move(state, legal))
        state, legal = to_state(obs), info["legal_actions"]
        done = terminated or truncated
    total[count] += reward; square[count] += reward * reward; hands[count] += 1

for c in range(13):
    mean = total[c] / hands[c]
    ci = 1.96 * np.sqrt((square[c] / hands[c] - mean ** 2) / hands[c])
    print(f"count {c - 6:+d}: hands {int(hands[c]):8,d}  average {mean:+.4f} (+-{ci:.4f})")
