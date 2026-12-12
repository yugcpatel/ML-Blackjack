"""
Q-learning with Hi-Lo card information AND bet sizing.
 
Every hand now has two decisions:
  1. BEFORE the cards: pick a bet size, looking only at the Hi-Lo count.
  2. AFTER the cards: play the hand (stand / hit / double) with the same
     Q-learning agent as before (q_learning_m2.py).
 
How it learns:
  - The playing table learns from the result PER UNIT BET (reward / bet), so a
    big bet does not change what the agent thinks of a move.
  - The betting table keeps, for each count and each bet size, the average money
    won so far. At test time it picks the bet with the best average.
"""
import argparse
import csv
import json
import time
from dataclasses import asdict
from pathlib import Path
 
import numpy as np
 
from src.q_learning.q_learning_m2 import (
    DOUBLE, NUM_COUNT_BINS, QLearningAgentM2, QLearningConfigM2, to_state,
)
from src.simulator import make_environment
 
 
class BetTable:
    """For each count (rows) and each bet size (columns): the average money won."""
 
    def __init__(self, bets, epsilon=0.1):
        self.bets = [float(b) for b in bets]
        self.epsilon = epsilon
        self.average = np.zeros((NUM_COUNT_BINS, len(self.bets)))
        self.visits = np.zeros((NUM_COUNT_BINS, len(self.bets)), dtype=np.int64)
 
    def best(self, count):
        return int(np.argmax(self.average[count]))
 
    def choose(self, count, rng):
        if rng.random() < self.epsilon:                    # sometimes try a random bet
            return int(rng.integers(len(self.bets)))
        return self.best(count)
 
    def update(self, count, index, money_won):
        # 1/n step = a plain running average, so old and new hands count equally
        self.visits[count, index] += 1
        n = self.visits[count, index]
        self.average[count, index] += (money_won - self.average[count, index]) / n
 
    def save(self, path):
        np.savez(path, bets=np.array(self.bets), average=self.average, visits=self.visits)
 
 
def train_with_bets(env, config):
    agent = QLearningAgentM2(config.alpha, config.epsilon, config.gamma, card_info="hilo")
    table = BetTable(env.allowed_bets, config.epsilon)
    rng = np.random.default_rng(config.seed)
 
    history = []
    money = bet_total = doubles = hands = 0.0
 
    for number in range(1, config.episodes + 1):
        # 1. The betting step: the game shows the count, we pick a bet.
        obs, info = env.reset(seed=config.seed if number == 1 else None)
        count = to_state(obs)[3]
        index = table.choose(count, rng)
        bet = table.bets[index]
        obs, _, _, _, info = env.step(bet)
 
        # 2. Playing the hand (same as before, but learning from reward per unit bet).
        state, legal, done = to_state(obs), info["legal_actions"], False
        while not done:
            action = agent.choose_action(state, legal, rng)
            next_obs, reward, terminated, truncated, info = env.step(action)
            next_state, next_legal = to_state(next_obs), info["legal_actions"]
            done = terminated or truncated
            agent.update(state, action, reward / bet, next_state, next_legal, done)
            doubles += int(action == DOUBLE)
            state, legal = next_state, next_legal
 
        table.update(count, index, reward)                 # reward = money won this hand
        money += reward
        bet_total += bet
        hands += 1
 
        if number % config.log_every == 0 or number == config.episodes:
            history.append({
                "episode": number,
                "block_episodes": int(hands),
                "average_reward": money / hands,           # money per hand
                "average_bet": bet_total / hands,
                "reward_per_unit_bet": money / bet_total,  # comparable with the flat-bet runs
                "double_rate": doubles / hands,
            })
            money = bet_total = doubles = hands = 0.0
 
    return agent, table, history
 
 
def evaluate(env, agent, table, episodes, seed):
    """Greedy test (no random moves, no random bets). Also works out what a flat bet of 1
    would have won on exactly the same hands, so the two can be compared fairly."""
    money = np.zeros(episodes)
    unit = np.zeros(episodes)                              # result per 1 unit bet
    bets = np.zeros(episodes)
    doubles = 0
 
    for i in range(episodes):
        obs, info = env.reset(seed=seed if i == 0 else None)
        bet = table.bets[table.best(to_state(obs)[3])]
        obs, _, _, _, info = env.step(bet)
        state, legal, done = to_state(obs), info["legal_actions"], False
        while not done:
            action = agent.best_action(state, legal)
            obs, reward, terminated, truncated, info = env.step(action)
            doubles += int(action == DOUBLE)
            state, legal = to_state(obs), info["legal_actions"]
            done = terminated or truncated
        money[i], unit[i], bets[i] = reward, reward / bet, bet
 
    def mean_and_ci(values):
        return float(values.mean()), float(1.96 * values.std(ddof=1) / np.sqrt(len(values)))
 
    mean, ci = mean_and_ci(money)
    flat_mean, flat_ci = mean_and_ci(unit)
    gain, gain_ci = mean_and_ci(money - unit)              # what bet sizing added, hand by hand
    return {
        "episodes": episodes, "seed": seed,
        "bet_sizing_average_reward": mean, "bet_sizing_ci95": ci,
        "flat_bet_average_reward": flat_mean, "flat_bet_ci95": flat_ci,
        "bet_sizing_gain": gain, "bet_sizing_gain_ci95": gain_ci,
        "average_bet": float(bets.mean()),
        "reward_per_unit_bet": float(money.sum() / bets.sum()),
        "flat_reward_per_unit_bet": flat_mean,
        "double_rate": doubles / episodes,
    }
 
 
def main():
    parser = argparse.ArgumentParser(description="Q-learning with Hi-Lo information and bet sizing.")
    parser.add_argument("--episodes", type=int, default=3_000_000)
    parser.add_argument("--alpha", type=float, default=0.005)
    parser.add_argument("--epsilon", type=float, default=0.1)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=100_000)
    parser.add_argument("--eval-episodes", type=int, default=200_000)
    parser.add_argument("--eval-seed", type=int, default=2026)
    parser.add_argument("--natural", action="store_true",
                        help="Pay 3:2 (1.5x) for a natural blackjack instead of 1:1")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    if args.output_dir is None:
        args.output_dir = Path("results/q_learning_m2_natural/bet" if args.natural
                               else "results/q_learning_m2/q_learning_bet")
 
    config = QLearningConfigM2(args.episodes, args.alpha, args.epsilon, args.gamma,
                               args.seed, args.log_every)
    env = make_environment(card_info="hilo", enable_bet_step=True, natural=args.natural, seed=args.seed)
    payout = "3:2" if args.natural else "1:1"
    print(f"Training Hi-Lo + bet sizing for {config.episodes:,} hands "
          f"(bets {env.allowed_bets}, blackjack pays {payout})...", flush=True)
    start = time.perf_counter()
    agent, table, history = train_with_bets(env, config)
    env.close()
    seconds = time.perf_counter() - start
 
    eval_env = make_environment(card_info="hilo", enable_bet_step=True, natural=args.natural, seed=args.eval_seed)
    result = evaluate(eval_env, agent, table, args.eval_episodes, args.eval_seed)
    eval_env.close()
 
    print(f"\nTest on {args.eval_episodes:,} hands (same hands for both rows):")
    print(f"  flat bet of 1  : {result['flat_bet_average_reward']:+.4f} per hand "
          f"(+-{result['flat_bet_ci95']:.4f})")
    print(f"  bet sizing     : {result['bet_sizing_average_reward']:+.4f} per hand "
          f"(+-{result['bet_sizing_ci95']:.4f}), average bet {result['average_bet']:.2f}")
    print(f"  bet sizing, per 1 unit bet: {result['reward_per_unit_bet']:+.4f}")
    print(f"  what bet sizing added: {result['bet_sizing_gain']:+.4f} per hand "
          f"(+-{result['bet_sizing_gain_ci95']:.4f})")
 
    print("\nBet the agent picks at each count (visits = hands seen at that count):")
    rows = []
    for position in range(NUM_COUNT_BINS):
        visits = int(table.visits[position].sum())
        chosen = table.bets[table.best(position)] if visits else None
        rows.append({"count": position - 6, "visits": visits, "chosen_bet": chosen})
        print(f"  count {position - 6:+d}: visits {visits:8,d}  bet {chosen}")
 
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    metadata = {"training": asdict(config), "bets": table.bets, "natural": args.natural,
                "training_seconds": seconds}
    agent.save(out / "q_learning_bet_play.npz", metadata)
    table.save(out / "q_learning_bet_table.npz")
    for name, data in (("history", history), ("bet_by_count", rows)):
        with (out / f"q_learning_bet_{name}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    (out / "q_learning_bet_results.json").write_text(
        json.dumps({"training_metadata": metadata, "evaluation": result}, indent=2) + "\n")
    print("\nSaved to", out)
 
 
if __name__ == "__main__":
    main()
 