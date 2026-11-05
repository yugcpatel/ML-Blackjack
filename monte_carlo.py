"""On-policy, first-visit Monte Carlo control with fixed epsilon exploration."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from baseline_policies import Policy, State

TABLE_SHAPE = (32, 11, 2, 2)
Transition = tuple[State, int, float]


@dataclass(frozen=True)
class TrainingConfig:
    episodes: int = 500_000
    epsilon: float = 0.1
    gamma: float = 1.0
    seed: int = 42
    log_every: int = 50_000

    def __post_init__(self) -> None:
        if self.episodes <= 0 or self.log_every <= 0:
            raise ValueError("episodes and log_every must be positive")
        if not 0 <= self.epsilon <= 1 or not 0 <= self.gamma <= 1:
            raise ValueError("epsilon and gamma must be between 0 and 1")
        if self.seed < 0:
            raise ValueError("seed must be nonnegative")


def generate_episode(
    env,
    policy: Policy,
    rng: np.random.Generator,
    *,
    seed: int | None = None,
) -> list[Transition]:
    """Record a complete hand; reject nonterminal truncation (incomplete return)."""
    state, _ = env.reset(seed=seed)
    episode = []
    while True:
        state = (int(state[0]), int(state[1]), int(state[2]))
        action = policy(state, rng)
        next_state, reward, terminated, truncated, _ = env.step(action)
        episode.append((state, action, float(reward)))
        if terminated:
            return episode
        if truncated:
            raise RuntimeError("Monte Carlo requires complete episodes; environment truncated")
        state = next_state


def discounted_returns(episode: list[Transition], gamma: float) -> list[float]:
    """Return G_t = R_(t+1) + gamma R_(t+2) + ... for every step."""
    returns = [0.0] * len(episode)
    total = 0.0
    for index in range(len(episode) - 1, -1, -1):
        total = episode[index][2] + gamma * total
        returns[index] = total
    return returns


class MonteCarloAgent:
    """Q and first-visit counts indexed by (total, upcard, usable ace, action)."""

    def __init__(self, epsilon: float = 0.1, gamma: float = 1.0) -> None:
        if not 0 <= epsilon <= 1 or not 0 <= gamma <= 1:
            raise ValueError("epsilon and gamma must be between 0 and 1")
        self.epsilon = epsilon
        self.gamma = gamma
        self.q_table = np.zeros(TABLE_SHAPE, dtype=np.float64)
        self.visit_counts = np.zeros(TABLE_SHAPE, dtype=np.int64)

    def greedy_policy(self, state: State, rng: np.random.Generator | None = None) -> int:
        """Choose argmax Q; exact ties deterministically favor stand (action 0)."""
        total, dealer, usable_ace = state
        # Convert bool ace flags to integers to avoid NumPy boolean indexing.
        values = self.q_table[total, dealer, int(usable_ace)]
        return int(values[1] > values[0])

    def epsilon_greedy_policy(self, state: State, rng: np.random.Generator) -> int:
        """Explore uniformly with probability epsilon, otherwise act greedily."""
        if rng.random() < self.epsilon:
            return int(rng.integers(2))
        return self.greedy_policy(state)

    def update(self, episode: list[Transition]) -> None:
        """Average returns at each pair's first occurrence, scanning forward."""
        returns = discounted_returns(episode, self.gamma)
        seen = set()
        for (state, action, _), total in zip(episode, returns):
            player, dealer, usable_ace = state
            key = (player, dealer, int(usable_ace), action)
            if key in seen:
                continue
            seen.add(key)
            self.visit_counts[key] += 1
            self.q_table[key] += (total - self.q_table[key]) / self.visit_counts[key]

    def save(self, path: str | Path, metadata: dict | None = None) -> None:
        """Store numeric tables and JSON metadata without Python pickles."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        settings = {
            "schema_version": 1,
            "epsilon": self.epsilon,
            "gamma": self.gamma,
            "metadata": metadata or {},
        }
        with path.open("wb") as output:
            np.savez_compressed(
                output, q_table=self.q_table, visit_counts=self.visit_counts,
                settings=np.array(json.dumps(settings)),
            )

    @classmethod
    def load(cls, path: str | Path) -> tuple[MonteCarloAgent, dict]:
        """Load a saved policy and its training/environment metadata."""
        with np.load(path, allow_pickle=False) as data:
            settings = json.loads(str(data["settings"].item()))
            if settings["schema_version"] != 1:
                raise ValueError("Unsupported agent schema version")
            agent = cls(settings["epsilon"], settings["gamma"])
            q_table, counts = data["q_table"], data["visit_counts"]
            if q_table.shape != TABLE_SHAPE or counts.shape != TABLE_SHAPE:
                raise ValueError("Invalid Blackjack table dimensions")
            if not np.isfinite(q_table).all() or (counts < 0).any():
                raise ValueError("Invalid Q-values or visit counts")
            agent.q_table = q_table.astype(np.float64, copy=False)
            agent.visit_counts = counts.astype(np.int64, copy=False)
        return agent, settings["metadata"]


def train(
    env, config: TrainingConfig,
) -> tuple[MonteCarloAgent, list[dict]]:
    """Train with exploration; retain block summaries rather than episode history."""
    agent = MonteCarloAgent(config.epsilon, config.gamma)
    rng = np.random.default_rng(config.seed)
    history = []
    block_reward = 0.0
    block_episodes = 0
    for number in range(1, config.episodes + 1):
        episode = generate_episode(
            env, agent.epsilon_greedy_policy, rng,
            seed=config.seed if number == 1 else None,
        )
        agent.update(episode)
        block_reward += sum(step[2] for step in episode)
        block_episodes += 1
        if number % config.log_every == 0 or number == config.episodes:
            history.append({
                "episode": number,
                "block_episodes": block_episodes,
                "average_reward": block_reward / block_episodes,
                "visited_state_action_pairs": int(np.count_nonzero(agent.visit_counts)),
            })
            block_reward = 0.0
            block_episodes = 0
    return agent, history
