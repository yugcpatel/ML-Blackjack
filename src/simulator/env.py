"""
src/simulator/env.py
====================
Core Gymnasium-compatible Blackjack Environment class.

Implements the exact state, action, and reward contracts required for team interface:
- Observation: (player_total: int [4-21], dealer_upcard: int [1-10], usable_ace: int [0, 1])
- Actions: Discrete(2) -> 0 = STAND, 1 = HIT
- Rewards: Win = +1.0, Loss/Bust = -1.0, Push = 0.0
"""

from __future__ import annotations

import sys
import os

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import numpy as np
from typing import Optional

# Safe stdout reconfigure for Windows console environments
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# Optional Gymnasium base class inheritance
try:
    import gymnasium as gym
    from gymnasium import spaces
    _BASE_CLASS = gym.Env
    _HAS_GYM = True
except ImportError:
    _HAS_GYM = False

    class _FakeSpaces:
        class Discrete:
            def __init__(self, n: int):
                self.n = n

            def sample(self) -> int:
                return 0

        class Tuple:
            def __init__(self, sps):
                self.spaces = sps

    spaces = _FakeSpaces()  # type: ignore[assignment]

    class _BASE_CLASS:  # type: ignore[no-redef]
        pass

from src.simulator.card import hand_to_str, card_to_str
from src.simulator.deck import Shoe
from src.simulator.rules import (
    hand_value,
    is_natural,
    play_dealer_turn,
    compute_reward,
    determine_outcome,
)


class BlackjackEnv(_BASE_CLASS):
    """
    Gymnasium-compatible Blackjack simulation environment.

    Parameters
    ----------
    num_decks : int
        Number of 52-card decks to use (default 1).
    reshuffle_every_hand : bool
        If True (Milestone 1 default), reshuffles every hand.
        If False (Milestone 2 persistent shoe), reshuffles only below penetration threshold.
    infinite_deck : bool
        If True, draws with replacement (matches Gymnasium Blackjack-v1 behavior).
    sab : bool
        If True (default), Sutton & Barto natural rules apply.
    natural : bool
        If True, pays +1.5 for natural (kept False for Sutton & Barto compliance).
    seed : int | None
        Optional initial random seed.
    penetration : float
        Shoe penetration fraction triggering reshuffle (default 0.25).
    """

    metadata = {"render_modes": ["ansi"], "render_mode": None}

    def __init__(
        self,
        num_decks: int = 1,
        reshuffle_every_hand: bool = True,
        infinite_deck: bool = False,
        sab: bool = True,
        natural: bool = False,
        seed: Optional[int] = None,
        penetration: float = 0.25,
    ) -> None:
        super().__init__()

        self.num_decks = num_decks
        self.reshuffle_every_hand = reshuffle_every_hand
        self.infinite_deck = infinite_deck
        self.sab = sab
        self.natural = natural
        self.penetration = penetration

        # Observation and Action spaces
        if _HAS_GYM:
            self.observation_space = spaces.Tuple(
                (
                    spaces.Discrete(32),   # player total 0-31
                    spaces.Discrete(11),   # dealer upcard 0-10
                    spaces.Discrete(2),    # usable ace 0-1
                )
            )
            self.action_space = spaces.Discrete(2)
        else:
            self.action_space = spaces.Discrete(2)

        # Random number generator & card shoe
        self.np_random: np.random.Generator = np.random.default_rng(seed)
        self.shoe = Shoe(
            num_decks=num_decks,
            reshuffle_every_hand=reshuffle_every_hand,
            infinite_deck=infinite_deck,
            penetration=penetration,
            rng=self.np_random,
        )

        # Hands state
        self.player_hand: list[int] = []
        self.dealer_hand: list[int] = []

    # ------------------------------------------------------------------
    # Internal state helpers
    # ------------------------------------------------------------------

    def _get_obs(self) -> tuple[int, int, int]:
        """Return observation tuple: (player_total, dealer_upcard, usable_ace) as ints."""
        pt, ua = hand_value(self.player_hand)
        dealer_upcard = self.dealer_hand[0] if self.dealer_hand else 0
        return (int(pt), int(dealer_upcard), int(ua))

    def _draw_card(self) -> int:
        """Draw one card from the shoe."""
        return self.shoe.draw()

    # ------------------------------------------------------------------
    # Gymnasium API: reset
    # ------------------------------------------------------------------

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[dict] = None,
    ) -> tuple[tuple[int, int, int], dict]:
        """
        Start a new hand / episode.

        Parameters
        ----------
        seed : int | None
            Optional new seed for RNG.
        options : dict | None
            Unused; accepted for Gymnasium signature compatibility.

        Returns
        -------
        observation : tuple[int, int, int]
            (player_total, dealer_upcard, usable_ace)
        info : dict
            Diagnostic dictionary with player_hand and dealer_upcard.
        """
        if seed is not None:
            self.np_random = np.random.default_rng(seed)
            self.shoe.set_rng(self.np_random)

        # Shoe preparation (fresh shuffle or penetration check)
        self.shoe.on_hand_start()

        # Deal initial 2 cards to player and 2 cards to dealer
        self.player_hand = [self._draw_card(), self._draw_card()]
        self.dealer_hand = [self._draw_card(), self._draw_card()]

        obs = self._get_obs()
        info = {
            "player_hand": list(self.player_hand),
            "dealer_upcard": self.dealer_hand[0],
        }
        return obs, info

    # ------------------------------------------------------------------
    # Gymnasium API: step
    # ------------------------------------------------------------------

    def step(
        self, action: int
    ) -> tuple[tuple[int, int, int], float, bool, bool, dict]:
        """
        Take an action (0 = STAND, 1 = HIT).

        Returns
        -------
        observation : tuple[int, int, int]
        reward : float (-1.0, 0.0, +1.0)
        terminated : bool
        truncated : bool (always False)
        info : dict
        """
        if action not in (0, 1):
            raise ValueError(f"Invalid action {action}. Must be 0 (STAND) or 1 (HIT).")

        # ---- ACTION 1: HIT ---------------------------------------------
        if action == 1:
            self.player_hand.append(self._draw_card())
            player_total, usable_ace = hand_value(self.player_hand)

            if player_total > 21:
                # Player busts: episode ends immediately, dealer does NOT draw
                obs = (int(player_total), int(self.dealer_hand[0]), int(usable_ace))
                info = {
                    "player_hand": list(self.player_hand),
                    "dealer_hand": list(self.dealer_hand),
                    "dealer_total": None,
                    "outcome": "loss",
                }
                return obs, -1.0, True, False, info

            # Hand continues
            obs = self._get_obs()
            return obs, 0.0, False, False, {
                "player_hand": list(self.player_hand),
                "dealer_upcard": self.dealer_hand[0],
            }

        # ---- ACTION 0: STAND -------------------------------------------
        # Dealer turn: dealer draws until total >= 17 (stands on soft 17)
        dealer_total, _ = play_dealer_turn(self.dealer_hand, self._draw_card)
        player_total, player_usable_ace = hand_value(self.player_hand)

        # Compute outcome and reward
        reward = compute_reward(
            self.player_hand,
            self.dealer_hand,
            player_total,
            dealer_total,
            sab=self.sab,
        )

        obs = (int(player_total), int(self.dealer_hand[0]), int(player_usable_ace))
        outcome = determine_outcome(reward)
        info = {
            "player_hand": list(self.player_hand),
            "dealer_hand": list(self.dealer_hand),
            "dealer_total": int(dealer_total),
            "outcome": outcome,
        }
        return obs, float(reward), True, False, info

    # ------------------------------------------------------------------
    # Rendering & Cleanup
    # ------------------------------------------------------------------

    def render(self) -> str:
        """Return an ANSI text view of current hand states."""
        pt, ua = hand_value(self.player_hand)
        dealer_upcard = self.dealer_hand[0] if self.dealer_hand else "?"
        lines = [
            f"  Player hand : {hand_to_str(self.player_hand)} -> total = {pt}"
            + (" (usable ace)" if ua else ""),
            f"  Dealer upcard: {card_to_str(dealer_upcard) if isinstance(dealer_upcard, int) else dealer_upcard} (hole hidden)",
        ]
        return "\n".join(lines)

    def close(self) -> None:
        pass

