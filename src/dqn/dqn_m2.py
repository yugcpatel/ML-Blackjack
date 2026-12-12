from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from src.simulator import card_hilo_value

STAND, HIT, DOUBLE = 0, 1, 2
NUM_OUTPUTS = 5


@dataclass(frozen=True)
class DQNConfigM2:
    episodes: int = 1_000_000
    gamma: float = 0.99
    learning_rate: float = 0.001
    batch_size: int = 32
    replay_capacity: int = 100_000
    learning_starts: int = 1_000
    train_every: int = 8
    target_update: int = 1_000
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 500_000
    seed: int = 42
    log_every: int = 50_000


class PublicCardTracker:
    """Build count features from cards exposed to the player, not hidden-card leaks."""

    def __init__(self, card_info: str, obs: tuple, info: dict[str, Any]) -> None:
        if card_info not in ("hilo", "exact"):
            raise ValueError("PublicCardTracker requires card_info='hilo' or 'exact'.")
        if info.get("phase") != "bet":
            raise ValueError(
                "Count-aware DQN episodes must start in the pre-deal betting phase."
            )

        self.card_info = card_info
        self.running_count = int(info["running_count"])
        self.remaining_cards = int(info["cards_remaining"])
        self.remaining_ranks = list(obs[3]) if card_info == "exact" else None
        self.player_cards: list[int] = []
        self.dealer_upcard: int | None = None

    def observe(self, obs: tuple, info: dict[str, Any]) -> tuple:
        if info.get("phase") == "play":
            self._observe_player_hand(info.get("player_hand", []))
            self._observe_upcard(info.get("dealer_upcard", 0))
            self.remaining_cards = int(info["cards_remaining"])

            dealer_hand = info.get("dealer_hand")
            if dealer_hand is not None:
                for card in dealer_hand[1:]:
                    self._count_visible_card(int(card))

        if self.card_info == "hilo":
            unseen_cards = self.remaining_cards
            if info.get("phase") == "play" and "dealer_hand" not in info:
                unseen_cards += 1
            decks_remaining = max(0.5, unseen_cards / 52.0)
            true_count = self.running_count / decks_remaining
            count_feature = int(max(-6, min(6, round(true_count))))
        else:
            count_feature = tuple(self.remaining_ranks or ())

        return (int(obs[0]), int(obs[1]), int(obs[2]), count_feature)

    def _observe_player_hand(self, hand: list[int]) -> None:
        if hand[: len(self.player_cards)] != self.player_cards:
            raise ValueError("Player hand changed unexpectedly while tracking public cards.")
        for card in hand[len(self.player_cards) :]:
            self._count_visible_card(int(card))
            self.player_cards.append(int(card))

    def _observe_upcard(self, upcard: int) -> None:
        if upcard and self.dealer_upcard is None:
            self._count_visible_card(int(upcard))
            self.dealer_upcard = int(upcard)
        elif upcard and self.dealer_upcard != int(upcard):
            raise ValueError("Dealer upcard changed unexpectedly while tracking public cards.")

    def _count_visible_card(self, card: int) -> None:
        self.running_count += card_hilo_value(card)
        if self.remaining_ranks is not None:
            self.remaining_ranks[card - 1] -= 1
            if self.remaining_ranks[card - 1] < 0:
                raise ValueError("Public card count fell below zero.")


def encode_state(
    obs: tuple,
    card_info: str,
    phase: str,
    current_bet: float,
    num_decks: int = 6,
) -> np.ndarray:
    """Convert the simulator observation and phase metadata into normalized inputs."""
    is_bet_phase = phase == "bet"
    features = [
        float(obs[0]) / 32.0,
        float(obs[1]) / 10.0,
        float(bool(obs[2])),
        float(is_bet_phase),
        0.0 if is_bet_phase else float(current_bet) / 5.0,
    ]

    if card_info == "hilo":
        features.append(float(obs[3]) / 6.0)
    elif card_info == "exact":
        if len(obs[3]) != 10:
            raise ValueError("Exact card information must contain 10 rank counts.")
        initial_counts = [4 * num_decks] * 9 + [16 * num_decks]
        features.extend(
            float(count) / max_count
            for count, max_count in zip(obs[3], initial_counts)
        )
    elif card_info != "none":
        raise ValueError(f"Unsupported card_info: {card_info}")

    return np.asarray(features, dtype=np.float32)


def _action_index(action: int, phase: str, allowed_bets: tuple[float, ...]) -> int:
    if phase == "bet":
        try:
            return allowed_bets.index(action)
        except ValueError as exc:
            raise ValueError(f"Bet {action} is not in allowed_bets={allowed_bets}.") from exc
    action_index = int(action)
    if action_index not in (STAND, HIT, DOUBLE):
        raise ValueError(f"Unsupported play action: {action}")
    return action_index


def _legal_mask(
    legal_actions: list[int],
    phase: str,
    allowed_bets: tuple[float, ...],
) -> np.ndarray:
    mask = np.zeros(NUM_OUTPUTS, dtype=np.bool_)
    for action in legal_actions:
        mask[_action_index(action, phase, allowed_bets)] = True
    if not mask.any():
        raise ValueError("The environment returned no legal actions.")
    return mask


class _QNetwork(nn.Module):
    def __init__(self, input_size: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, NUM_OUTPUTS),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.layers(state)


class _ReplayBuffer:
    def __init__(self, capacity: int, input_size: int) -> None:
        self.capacity = capacity
        self.states = np.empty((capacity, input_size), dtype=np.float32)
        self.actions = np.empty(capacity, dtype=np.int64)
        self.rewards = np.empty(capacity, dtype=np.float32)
        self.next_states = np.empty((capacity, input_size), dtype=np.float32)
        self.dones = np.empty(capacity, dtype=np.float32)
        self.masks = np.empty((capacity, NUM_OUTPUTS), dtype=np.bool_)
        self.size = 0
        self.next_index = 0

    def add(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
        next_legal_mask: np.ndarray,
    ) -> None:
        idx = self.next_index
        self.states[idx] = state
        self.actions[idx] = action
        self.rewards[idx] = reward
        self.next_states[idx] = next_state
        self.dones[idx] = float(done)
        self.masks[idx] = next_legal_mask
        if self.size < self.capacity:
            self.size += 1
        self.next_index = (idx + 1) % self.capacity

    def sample(
        self, size: int, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        indices = rng.choice(self.size, size=size, replace=False)
        return (
            self.states[indices],
            self.actions[indices],
            self.rewards[indices],
            self.next_states[indices],
            self.dones[indices],
            self.masks[indices],
        )

    def __len__(self) -> int:
        return self.size


class DQNAgentM2:
    def __init__(
        self,
        input_size: int,
        *,
        gamma: float = 0.99,
        learning_rate: float = 0.001,
        allowed_bets: tuple[float, ...] = (1, 2, 3, 4, 5),
        seed: int = 42,
        device: str = "cpu",
    ) -> None:
        if input_size <= 0:
            raise ValueError("input_size must be positive.")
        if not allowed_bets:
            raise ValueError("allowed_bets must contain at least one bet.")

        self.input_size = input_size
        self.gamma = gamma
        self.allowed_bets = tuple(allowed_bets)
        if len(self.allowed_bets) > NUM_OUTPUTS:
            raise ValueError(f"At most {NUM_OUTPUTS} bet options are supported.")
        self.device = torch.device(device)
        if self.device.type == "cpu" and torch.get_num_threads() > 1:
            torch.set_num_threads(1)
        torch.manual_seed(seed)
        self.online = _QNetwork(input_size).to(self.device)
        self.target = _QNetwork(input_size).to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=learning_rate)
        self.gradient_steps = 0

    def choose_action(
        self,
        state: np.ndarray,
        legal_actions: list[int],
        phase: str,
        rng: np.random.Generator,
        epsilon: float = 0.0,
    ) -> int:
        if rng.random() < epsilon:
            return int(legal_actions[int(rng.integers(len(legal_actions)))])

        mask = _legal_mask(legal_actions, phase, self.allowed_bets)
        with torch.inference_mode():
            state_tensor = torch.as_tensor(state, dtype=torch.float32, device=self.device)
            q_values = self.online(state_tensor).cpu().numpy()
        best_index = int(np.argmax(np.where(mask, q_values, -np.inf)))
        return self._index_action(best_index, phase)

    def _index_action(self, index: int, phase: str) -> int:
        return int(self.allowed_bets[index]) if phase == "bet" else index

    def optimize(
        self,
        batch: list[tuple] | tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    ) -> float:
        if isinstance(batch, tuple):
            states, actions, rewards, next_states, dones, masks = batch
            state_tensor = torch.as_tensor(states, dtype=torch.float32, device=self.device)
            action_tensor = torch.as_tensor(actions, dtype=torch.long, device=self.device)
            reward_tensor = torch.as_tensor(rewards, dtype=torch.float32, device=self.device)
            next_tensor = torch.as_tensor(next_states, dtype=torch.float32, device=self.device)
            done_tensor = torch.as_tensor(dones, dtype=torch.float32, device=self.device)
            mask_tensor = torch.as_tensor(masks, dtype=torch.bool, device=self.device)
        else:
            states, actions, rewards, next_states, dones, masks = zip(*batch)
            state_tensor = torch.as_tensor(np.asarray(states), dtype=torch.float32, device=self.device)
            action_tensor = torch.as_tensor(actions, dtype=torch.long, device=self.device)
            reward_tensor = torch.as_tensor(rewards, dtype=torch.float32, device=self.device)
            next_tensor = torch.as_tensor(np.asarray(next_states), dtype=torch.float32, device=self.device)
            done_tensor = torch.as_tensor(dones, dtype=torch.float32, device=self.device)
            mask_tensor = torch.as_tensor(np.asarray(masks), dtype=torch.bool, device=self.device)

        predicted = self.online(state_tensor).gather(1, action_tensor.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            next_values = self.target(next_tensor).masked_fill(~mask_tensor, -torch.inf)
            max_next = next_values.max(dim=1).values
            max_next = torch.where(done_tensor.bool(), torch.zeros_like(max_next), max_next)
            targets = reward_tensor + self.gamma * max_next

        loss = nn.functional.smooth_l1_loss(predicted, targets)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), max_norm=10.0)
        self.optimizer.step()
        self.gradient_steps += 1
        return float(loss.detach().cpu())

    def update_target(self) -> None:
        self.target.load_state_dict(self.online.state_dict())

    def save(self, path: str | Path, metadata: dict | None = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": self.online.state_dict(),
                "settings": {
                    "input_size": self.input_size,
                    "gamma": self.gamma,
                    "allowed_bets": self.allowed_bets,
                },
                "metadata": metadata or {},
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> tuple[DQNAgentM2, dict]:
        payload = torch.load(path, map_location=device, weights_only=True)
        settings = payload["settings"]
        agent = cls(
            settings["input_size"],
            gamma=settings["gamma"],
            allowed_bets=tuple(settings["allowed_bets"]),
            device=device,
        )
        agent.online.load_state_dict(payload["state_dict"])
        agent.update_target()
        return agent, payload["metadata"]


def _card_feature_observation(
    tracker: PublicCardTracker | None,
    obs: tuple,
    info: dict[str, Any],
) -> tuple:
    return tracker.observe(obs, info) if tracker is not None else obs


def _make_tracker(card_info: str, obs: tuple, info: dict[str, Any]) -> PublicCardTracker | None:
    if card_info in ("hilo", "exact"):
        return PublicCardTracker(card_info, obs, info)
    return None


def _state_from(
    obs: tuple,
    info: dict[str, Any],
    card_info: str,
    num_decks: int,
) -> np.ndarray:
    return encode_state(
        obs,
        card_info,
        info["phase"],
        info["current_bet"],
        num_decks,
    )


def _epsilon(step: int, config: DQNConfigM2) -> float:
    progress = min(1.0, step / max(1, config.epsilon_decay_steps))
    return config.epsilon_start + progress * (config.epsilon_end - config.epsilon_start)


def train(
    env,
    config: DQNConfigM2,
    device: str = "cpu",
) -> tuple[DQNAgentM2, list[dict]]:
    if config.episodes <= 0 or config.log_every <= 0:
        raise ValueError("episodes and log_every must be positive.")
    if config.batch_size <= 0 or config.replay_capacity < config.batch_size:
        raise ValueError("replay_capacity must be at least the positive batch_size.")
    if config.train_every <= 0 or config.target_update <= 0:
        raise ValueError("train_every and target_update must be positive.")
    if not 0.0 <= config.gamma <= 1.0:
        raise ValueError("gamma must be between 0 and 1.")
    if env.card_info != "none" and not env.enable_bet_step:
        raise ValueError("Count-aware DQN training requires enable_bet_step=True.")

    input_size = 5 + (1 if env.card_info == "hilo" else 10 if env.card_info == "exact" else 0)
    allowed_bets = tuple(float(bet) for bet in env.allowed_bets)
    agent = DQNAgentM2(
        input_size,
        gamma=config.gamma,
        learning_rate=config.learning_rate,
        allowed_bets=allowed_bets,
        seed=config.seed,
        device=device,
    )
    replay = _ReplayBuffer(config.replay_capacity, input_size)
    rng = np.random.default_rng(config.seed)
    history: list[dict] = []
    episode_reward = 0.0
    block_reward = 0.0
    block_episodes = 0
    block_doubles = 0
    block_bet_total = 0.0
    environment_steps = 0
    losses: list[float] = []

    for episode in range(1, config.episodes + 1):
        obs, info = env.reset(seed=config.seed if episode == 1 else None)
        tracker = _make_tracker(env.card_info, obs, info)
        obs = _card_feature_observation(tracker, obs, info)
        state = _state_from(obs, info, env.card_info, env.num_decks)
        episode_reward = 0.0
        done = False

        while not done:
            phase = info["phase"]
            legal = info["legal_actions"]
            action = agent.choose_action(
                state, legal, phase, rng, epsilon=_epsilon(environment_steps, config)
            )
            action_index = _action_index(action, phase, allowed_bets)
            next_obs, reward, terminated, truncated, next_info = env.step(action)
            done = terminated or truncated

            next_obs = _card_feature_observation(tracker, next_obs, next_info)
            next_state = _state_from(next_obs, next_info, env.card_info, env.num_decks)
            next_mask = (
                np.zeros(NUM_OUTPUTS, dtype=np.bool_)
                if done
                else _legal_mask(next_info["legal_actions"], next_info["phase"], allowed_bets)
            )
            replay.add(state, action_index, float(reward), next_state, done, next_mask)
            episode_reward += float(reward)
            block_doubles += int(phase == "play" and action == DOUBLE)
            if phase == "bet":
                block_bet_total += float(action)

            environment_steps += 1
            if (
                len(replay) >= max(config.learning_starts, config.batch_size)
                and environment_steps % config.train_every == 0
            ):
                losses.append(agent.optimize(replay.sample(config.batch_size, rng)))
                if agent.gradient_steps % config.target_update == 0:
                    agent.update_target()

            obs, info, state = next_obs, next_info, next_state

        block_reward += episode_reward
        block_episodes += 1
        if episode % config.log_every == 0 or episode == config.episodes:
            history.append(
                {
                    "episode": episode,
                    "block_episodes": block_episodes,
                    "average_reward": block_reward / block_episodes,
                    "double_rate": block_doubles / block_episodes,
                    "average_bet": block_bet_total / block_episodes,
                    "mean_loss": float(np.mean(losses)) if losses else 0.0,
                }
            )
            block_reward = 0.0
            block_episodes = 0
            block_doubles = 0
            block_bet_total = 0.0
            losses.clear()

    return agent, history


def evaluate(
    env,
    agent: DQNAgentM2,
    episodes: int,
    seed: int,
) -> dict:
    if episodes <= 0:
        raise ValueError("episodes must be positive.")

    rng = np.random.default_rng(seed)
    wins = losses = ties = doubles = 0
    total_reward = total_squared_reward = total_bet = 0.0

    for episode in range(episodes):
        obs, info = env.reset(seed=seed if episode == 0 else None)
        tracker = _make_tracker(env.card_info, obs, info)
        obs = _card_feature_observation(tracker, obs, info)
        state = _state_from(obs, info, env.card_info, env.num_decks)
        reward = 0.0
        done = False

        while not done:
            phase = info["phase"]
            action = agent.choose_action(state, info["legal_actions"], phase, rng)
            if phase == "bet":
                total_bet += float(action)
            else:
                doubles += int(action == DOUBLE)
            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            next_obs = _card_feature_observation(tracker, next_obs, info)
            state = _state_from(next_obs, info, env.card_info, env.num_decks)

        wins += int(reward > 0)
        losses += int(reward < 0)
        ties += int(reward == 0)
        total_reward += reward
        total_squared_reward += reward * reward

    mean = total_reward / episodes
    variance = max(0.0, total_squared_reward / episodes - mean * mean)
    return {
        "episodes": episodes,
        "seed": seed,
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "win_rate": wins / episodes,
        "loss_rate": losses / episodes,
        "tie_rate": ties / episodes,
        "double_rate": doubles / episodes,
        "average_bet": total_bet / episodes if env.enable_bet_step else 1.0,
        "average_reward": mean,
        "ci95_per_hand": 1.96 * (variance / episodes) ** 0.5,
    }


def config_dict(config: DQNConfigM2) -> dict:
    return asdict(config)


def save_json(path: str | Path, value: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
