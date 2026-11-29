from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

STAND, HIT, DOUBLE = 0, 1, 2
NUM_ACTIONS = 3

# The game reports the Hi-Lo count as -6 ... +6. A table has no position -3,
# so we add COUNT_SHIFT to turn it into a position 0 ... 12.
COUNT_SHIFT = 6
NUM_COUNT_BINS = 13

State = tuple[int, ...]


def table_shape(card_info: str) -> tuple[int, ...]:
    if card_info == "none":
        return (32, 11, 2, NUM_ACTIONS)                   # (player total, dealer card, usable ace, move)
    if card_info == "hilo":
        return (32, 11, 2, NUM_COUNT_BINS, NUM_ACTIONS)   # the same, plus the Hi-Lo count
    raise ValueError(f"card_info must be 'none' or 'hilo', not {card_info!r}")


TABLE_SHAPE = table_shape("none")


@dataclass(frozen=True)
class QLearningConfigM2:
    episodes: int = 1_000_000
    alpha: float = 0.005
    epsilon: float = 0.1
    gamma: float = 1.0
    seed: int = 42
    log_every: int = 50_000


def to_state(obs) -> State:
    state = (int(obs[0]), int(obs[1]), int(obs[2]))
    if len(obs) == 4:                                     # the game also gave us the Hi-Lo count
        count_position = int(obs[3]) + COUNT_SHIFT
        if not 0 <= count_position < NUM_COUNT_BINS:
            raise ValueError(f"Hi-Lo count {obs[3]} is outside the expected range -6 to +6")
        state += (count_position,)
    return state


class QLearningAgentM2:
    def __init__(self, alpha: float = 0.005, epsilon: float = 0.1, gamma: float = 1.0,
                 card_info: str = "none") -> None:
        self.alpha = alpha
        self.epsilon = epsilon
        self.gamma = gamma
        self.card_info = card_info
        self.q_table = np.zeros(table_shape(card_info), dtype=np.float64)

    def best_action(self, state: State, legal: list[int]) -> int:
        scores = np.full(NUM_ACTIONS, -np.inf)
        scores[legal] = self.q_table[state][legal]
        return int(np.argmax(scores))

    def choose_action(self, state: State, legal: list[int], rng: np.random.Generator) -> int:
        if rng.random() < self.epsilon:
            return int(legal[rng.integers(len(legal))])
        return self.best_action(state, legal)

    def update(self, state, action, reward, next_state, next_legal, done) -> None:
        key = tuple(state) + (action,)
        if done:
            target = reward
        else:
            target = reward + self.gamma * self.q_table[tuple(next_state)][next_legal].max()
        self.q_table[key] += self.alpha * (target - self.q_table[key])

    def save(self, path, metadata: dict | None = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        settings = {"alpha": self.alpha, "epsilon": self.epsilon, "gamma": self.gamma,
                    "card_info": self.card_info, "metadata": metadata or {}}
        np.savez_compressed(path, q_table=self.q_table,
                            settings=np.array(json.dumps(settings)))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            settings = json.loads(str(data["settings"].item()))
            card_info = settings.get("card_info", "none")   # older saved files have no card_info
            agent = cls(settings["alpha"], settings["epsilon"], settings["gamma"], card_info)
            q_table = data["q_table"].astype(np.float64)
            if q_table.shape != agent.q_table.shape:
                raise ValueError("Saved table does not match its card_info setting")
            agent.q_table = q_table
        return agent, settings["metadata"]


def train(env, config: QLearningConfigM2) -> tuple[QLearningAgentM2, list[dict]]:
    if env.card_info not in ("none", "hilo"):
        raise ValueError("This version supports card_info='none' or 'hilo'.")

    agent = QLearningAgentM2(config.alpha, config.epsilon, config.gamma, card_info=env.card_info)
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
