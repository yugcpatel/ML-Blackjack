from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from src.monte_carlo import TABLE_SHAPE

State = tuple[int, int, int] # (total, dealer_card, has_ace)


@dataclass(frozen=True)
class QLearningConfig:
    episodes: int = 1000_000
    alpha: float = 0.005
    epsilon: float = 0.1
    gamma: float = 1.0
    seed: int = 42
    log_every: int = 50_000


class QLearningAgent:
    def __init__(self, alpha: float = 0.005, epsilon: float = 0.1, gamma: float = 1.0) -> None:
        self.alpha = alpha
        self.epsilon = epsilon
        self.gamma = gamma
        self.q_table = np.zeros(TABLE_SHAPE, dtype=np.float64)

    def greedy_policy(self, state: State, rng=None) -> int:
        """Pick the move with the higher score. Used when testing the trained agent."""
        total, dealer, ace = state
        values = self.q_table[total, dealer, int(ace)]
        return int(values[1] > values[0])

    def epsilon_greedy_policy(self, state: State, rng: np.random.Generator) -> int:
        """Pick a random move with probability epsilon, otherwise the best move.
        Used during training so the agent keeps trying alternatives."""
        if rng.random() < self.epsilon:
            return int(rng.integers(2))
        return self.greedy_policy(state)

    def update(self, state, action, reward, next_state, done) -> None:
        """Nudge one score toward what the move just made turned out to be worth.
 
        Rule:  Q(s, a)  <-  Q(s, a) + alpha * (target - Q(s, a))
        """
        total, dealer, ace = state
        key = (total, dealer, int(ace), action)
        if done:
            target = reward
        else:
            n_total, n_dealer, n_ace = next_state
            best_next = self.q_table[n_total, n_dealer, int(n_ace)].max()
            target = reward + self.gamma * best_next
        self.q_table[key] += self.alpha * (target - self.q_table[key])

    def save(self, path, metadata: dict | None = None) -> None:
        """Save the table and settings to one .npz file (no pickle).
        `metadata` is a free-form dict, e.g. the game rules used for training."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        settings = {"alpha": self.alpha, "epsilon": self.epsilon,
                    "gamma": self.gamma, "metadata": metadata or {}}
        np.savez_compressed(path, q_table=self.q_table,
                            settings=np.array(json.dumps(settings)))

    @classmethod
    def load(cls, path):
        """Load a saved agent. Returns (agent, metadata)."""
        with np.load(path, allow_pickle=False) as data:
            settings = json.loads(str(data["settings"].item()))
            agent = cls(settings["alpha"], settings["epsilon"], settings["gamma"])
            agent.q_table = data["q_table"].astype(np.float64)
        return agent, settings["metadata"]


def train(env, config: QLearningConfig) -> tuple[QLearningAgent, list[dict]]:
    """Play `config.episodes` practice hands, learning after every move.
 
    Returns the trained agent and a history: one row per block of hands with the
    average reward. That average includes the random exploratory moves, so it
    understates the agent's real skill (see evaluate() in train_q_learning.py).
    """
    agent = QLearningAgent(config.alpha, config.epsilon, config.gamma)
    rng = np.random.default_rng(config.seed)
    history = []
    block_reward = 0.0
    block_episodes = 0

    for number in range(1, config.episodes + 1):
        state, _ = env.reset(seed=config.seed if number == 1 else None)
        state = (int(state[0]), int(state[1]), int(state[2]))
        done = False

        # Play the hand: choose a move, play it, learn from it, repeat until it ends.
        while not done:
            action = agent.epsilon_greedy_policy(state, rng)
            next_state, reward, terminated, truncated, _ = env.step(action)
            next_state = (int(next_state[0]), int(next_state[1]), int(next_state[2]))
            done = terminated or truncated

            agent.update(state, action, reward, next_state, done)
            block_reward += reward
            state = next_state
            
        # Every `log_every` hands (and at the very end), record the block's average.
        block_episodes += 1
        if number % config.log_every == 0 or number == config.episodes:
            history.append({
                "episode": number,
                "block_episodes": block_episodes,
                "average_reward": block_reward / block_episodes,
            })
            block_reward = 0.0
            block_episodes = 0

    return agent, history