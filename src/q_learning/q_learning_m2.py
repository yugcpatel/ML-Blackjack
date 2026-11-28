from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

STAND, HIT, DOUBLE = 0, 1, 2
NUM_ACTIONS = 3
TABLE_SHAPE = (32, 11, 2, NUM_ACTIONS)   # (player total, dealer card, usable ace, move)

State = tuple[int, int, int]


@dataclass(frozen=True)
class QLearningConfigM2:
    episodes: int = 1_000_000
    alpha: float = 0.005
    epsilon: float = 0.1
    gamma: float = 1.0
    seed: int = 42
    log_every: int = 50_000


def to_state(obs) -> State:
    return (int(obs[0]), int(obs[1]), int(obs[2]))


class QLearningAgentM2:
    def __init__(self, alpha: float = 0.005, epsilon: float = 0.1, gamma: float = 1.0) -> None:
        self.alpha = alpha
        self.epsilon = epsilon
        self.gamma = gamma
        self.q_table = np.zeros(TABLE_SHAPE, dtype=np.float64)

    def best_action(self, state: State, legal: list[int]) -> int:
        total, dealer, ace = state
        scores = np.full(NUM_ACTIONS, -np.inf)
        scores[legal] = self.q_table[total, dealer, ace][legal]
        return int(np.argmax(scores))

    def choose_action(self, state: State, legal: list[int], rng: np.random.Generator) -> int:
        if rng.random() < self.epsilon:
            return int(legal[rng.integers(len(legal))])
        return self.best_action(state, legal)

    def update(self, state, action, reward, next_state, next_legal, done) -> None:
        key = (state[0], state[1], state[2], action)
        if done:
            target = reward
        else:
            next_scores = self.q_table[next_state[0], next_state[1], next_state[2]]
            target = reward + self.gamma * next_scores[next_legal].max()
        self.q_table[key] += self.alpha * (target - self.q_table[key])

    def save(self, path, metadata: dict | None = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        settings = {"alpha": self.alpha, "epsilon": self.epsilon,
                    "gamma": self.gamma, "metadata": metadata or {}}
        np.savez_compressed(path, q_table=self.q_table,
                            settings=np.array(json.dumps(settings)))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            settings = json.loads(str(data["settings"].item()))
            agent = cls(settings["alpha"], settings["epsilon"], settings["gamma"])
            agent.q_table = data["q_table"].astype(np.float64)
        return agent, settings["metadata"]


def train(env, config: QLearningConfigM2) -> tuple[QLearningAgentM2, list[dict]]:
    if env.card_info != "none":
        raise ValueError("This version only supports card_info='none'.")

    agent = QLearningAgentM2(config.alpha, config.epsilon, config.gamma)
    rng = np.random.default_rng(config.seed)

    history = []
    block_reward = 0.0
    block_hands = 0
    block_doubles = 0

    for number in range(1, config.episodes + 1):
        obs, info = env.reset(seed=config.seed if number == 1 else None)
        state = to_state(obs)
        legal = info["legal_actions"]
        done = False

        while not done:
            action = agent.choose_action(state, legal, rng)
            next_obs, reward, terminated, truncated, info = env.step(action)
            next_state = to_state(next_obs)
            next_legal = info["legal_actions"]
            done = terminated or truncated

            agent.update(state, action, reward, next_state, next_legal, done)
            block_reward += reward
            block_doubles += int(action == DOUBLE)
            state, legal = next_state, next_legal

        block_hands += 1
        if number % config.log_every == 0 or number == config.episodes:
            history.append({
                "episode": number,
                "block_episodes": block_hands,
                "average_reward": block_reward / block_hands,
                "double_rate": block_doubles / block_hands,
            })
            block_reward = 0.0
            block_hands = 0
            block_doubles = 0

    return agent, history