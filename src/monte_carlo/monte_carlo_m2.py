"""First-visit Monte Carlo control for the shared Milestone 2 simulator."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Callable

import numpy as np

from src.baseline_policies import basic_strategy_policy
from src.monte_carlo import discounted_returns
from src.simulator import ACTION_DOUBLE, ACTION_HIT, ACTION_STAND, BlackjackEnv

CARD_LEVELS = ("none", "hilo")
State = tuple[int, ...]
Transition = tuple[State, int, float]
Policy = Callable[[tuple, list[int], np.random.Generator], int]


@dataclass(frozen=True)
class MonteCarloConfigM2:
    episodes: int = 1_000_000
    epsilon: float = 0.1
    gamma: float = 1.0
    seed: int = 42
    log_every: int = 50_000

    def __post_init__(self) -> None:
        if self.episodes < 1 or self.log_every < 1 or self.seed < 0:
            raise ValueError("Use positive hand and logging counts and a nonnegative seed.")
        if not 0 <= self.epsilon <= 1 or not 0 <= self.gamma <= 1:
            raise ValueError("epsilon and gamma must be between 0 and 1.")


def basic_strategy_action(obs: tuple, legal: list[int]) -> int:
    """Total-dependent six-deck S17 reference with doubling and no splits."""
    total, dealer, ace = obs[:3]
    if ACTION_DOUBLE in legal:
        if ace:
            double = (
                (total in (13, 14) and dealer in (5, 6))
                or (total in (15, 16) and 4 <= dealer <= 6)
                or (total in (17, 18) and 3 <= dealer <= 6)
            )
        else:
            double = (
                (total == 9 and 3 <= dealer <= 6)
                or (total == 10 and 2 <= dealer <= 9)
                or (total == 11 and 2 <= dealer <= 10)
            )
        if double:
            return ACTION_DOUBLE
    return basic_strategy_policy((total, dealer, ace))


def state_key(obs: tuple, legal: list[int]) -> State:
    """Keep opening and later decisions separate, including natural 21."""
    state = (int(obs[0]), int(obs[1]), int(obs[2]), int(ACTION_DOUBLE in legal))
    if len(obs) == 4:
        state += (int(obs[3]) + 6,)
    return state


def opening_bet(obs: tuple, legal: list[int], mode: str) -> int:
    """Set the wager using only the pre-deal observation."""
    desired = 1
    if mode == "ramp":
        desired = max(1, min(5, int(obs[3])))
    return max(bet for bet in legal if bet <= desired)


class MonteCarloAgentM2:
    def __init__(self, card_info: str, epsilon: float = 0.1, gamma: float = 1.0) -> None:
        if card_info not in CARD_LEVELS:
            raise ValueError("Tabular Monte Carlo supports none and Hi-Lo.")
        self.card_info = card_info
        self.epsilon = epsilon
        self.gamma = gamma
        shape = (32, 11, 2, 2) + ((13,) if card_info == "hilo" else ()) + (3,)
        self.q_table = np.zeros(shape, dtype=np.float64)
        self.visit_counts = np.zeros(shape, dtype=np.int64)

    def greedy_action(self, obs: tuple, legal: list[int], rng=None) -> int:
        state = state_key(obs, legal)
        counts = self.visit_counts[state]
        values = self.q_table[state]
        visited = [action for action in sorted(legal) if counts[action]]
        if not visited:
            return basic_strategy_action(obs, legal)
        return max(visited, key=values.__getitem__)

    def choose_action(self, obs: tuple, legal: list[int], rng: np.random.Generator) -> int:
        if rng.random() < self.epsilon:
            return legal[int(rng.integers(len(legal)))]
        return self.greedy_action(obs, legal)

    def update(self, episode: list[Transition]) -> None:
        seen = set()
        for (state, action, _), value in zip(episode, discounted_returns(episode, self.gamma)):
            key = state + (action,)
            if key in seen:
                continue
            seen.add(key)
            self.visit_counts[key] += 1
            self.q_table[key] += (value - self.q_table[key]) / self.visit_counts[key]

    def save(self, path: Path, metadata: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        settings = dict(
            card_info=self.card_info, epsilon=self.epsilon, gamma=self.gamma, metadata=metadata,
        )
        np.savez_compressed(
            path, q_table=self.q_table, visit_counts=self.visit_counts,
            settings=np.array(json.dumps(settings)),
        )

    @classmethod
    def load(cls, path: Path) -> tuple[MonteCarloAgentM2, dict]:
        with np.load(path, allow_pickle=False) as data:
            settings = json.loads(str(data["settings"].item()))
            agent = cls(settings["card_info"], settings["epsilon"], settings["gamma"])
            q_table, counts = data["q_table"], data["visit_counts"]
            if q_table.shape != agent.q_table.shape or counts.shape != agent.visit_counts.shape:
                raise ValueError("Invalid Milestone 2 Monte Carlo table dimensions.")
            agent.q_table = q_table
            agent.visit_counts = counts
        return agent, settings["metadata"]


def play_hand(
    env: BlackjackEnv,
    policy: Policy,
    rng: np.random.Generator,
    *,
    seed: int | None = None,
    bet_mode: str = "fixed",
    on_decision: Callable[[tuple, list[int], int], None] | None = None,
) -> tuple[float, int, bool]:
    obs, info = env.reset(seed=seed)
    bet = 1
    if info["phase"] == "bet":
        bet = opening_bet(obs, info["legal_actions"], bet_mode)
        obs, _, terminated, truncated, info = env.step(bet)
        if terminated or truncated or info["phase"] != "play":
            raise RuntimeError("The pre-deal bet did not start play.")
    total_reward = 0.0
    while True:
        legal = info["legal_actions"]
        action = policy(obs, legal, rng)
        if on_decision is not None:
            on_decision(obs, legal, action)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        if truncated:
            raise RuntimeError("Milestone 2 experiments require complete hands.")
        if terminated:
            return total_reward, bet, action == ACTION_DOUBLE


def train(
    env: BlackjackEnv, config: MonteCarloConfigM2, bet_mode: str = "fixed",
) -> tuple[MonteCarloAgentM2, list[dict]]:
    agent = MonteCarloAgentM2(env.card_info, config.epsilon, config.gamma)
    rng = np.random.default_rng(config.seed)
    history = []
    block_reward = block_bet = 0.0
    block_hands = block_doubles = 0
    episode: list[Transition] = []

    def record(obs: tuple, legal: list[int], action: int) -> None:
        episode.append((state_key(obs, legal), action, 0.0))

    for number in range(1, config.episodes + 1):
        reward, bet, doubled = play_hand(
            env, agent.choose_action, rng, seed=config.seed if number == 1 else None,
            bet_mode=bet_mode, on_decision=record,
        )
        state, action, _ = episode[-1]
        episode[-1] = (state, action, reward)
        agent.update(episode)
        episode.clear()
        block_reward += reward
        block_bet += bet
        block_doubles += doubled
        block_hands += 1
        if number % config.log_every == 0 or number == config.episodes:
            history.append({
                "episode": number,
                "block_episodes": block_hands,
                "average_reward": block_reward / block_hands,
                "double_rate": block_doubles / block_hands,
                "average_bet": block_bet / block_hands,
                "visited_state_action_pairs": int(np.count_nonzero(agent.visit_counts)),
            })
            block_reward = block_bet = 0.0
            block_hands = block_doubles = 0
    return agent, history
