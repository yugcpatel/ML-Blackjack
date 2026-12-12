"""
src/simulator/env.py
====================
Upgraded Gymnasium-compatible Blackjack Environment for Milestone 2.

Features:
- Actions: STAND (0), HIT (1), DOUBLE (2).
- Legal-move tracking & action masks (DOUBLE only valid on initial 2-card hand).
- Multi-deck persistent shoe with penetration threshold (default 6 decks, 25% penetration).
- Three levels of card information: "none", "hilo" (binned true count [-6, +6]), and "exact" (remaining counts by rank).
- Optional pre-deal betting phase ("the bet step") for variable bet sizing before cards are dealt.
- 100% backward compatible with Milestone 1 baseline numbers and interfaces.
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
    ACTION_STAND,
    ACTION_HIT,
    ACTION_DOUBLE,
    ACTION_NAMES,
    hand_value,
    is_natural,
    play_dealer_turn,
    compute_reward,
    determine_outcome,
    get_legal_actions,
)


class BlackjackEnv(_BASE_CLASS):
    """
    Gymnasium-compatible Blackjack simulation environment supporting Milestone 2 upgrades.

    Parameters
    ----------
    num_decks : int
        Number of standard 52-card decks in the shoe (default 1 for backwards compatibility;
        make_environment uses 6 for M2).
    reshuffle_every_hand : bool
        If True (default), fresh shuffle on every reset (M1 default).
        If False, shoe persists across hands until penetration threshold is met (M2 default).
    infinite_deck : bool
        If True, draws with replacement (matches Gymnasium Blackjack-v1 behavior).
    sab : bool
        If True (default), Sutton & Barto natural rules apply.
    natural : bool
        If True, a natural blackjack pays +1.5 (casino 3:2). Default False (pays +1.0, Sutton & Barto).
    seed : int | None
        Optional initial random seed.
    penetration : float
        Shoe penetration fraction triggering reshuffle in persistent mode (default 0.25).
    card_info : str
        Level of card information returned in observation:
        - "none" : (player_total, dealer_upcard, usable_ace) [3-tuple] (M1 compatibility)
        - "hilo" : (player_total, dealer_upcard, usable_ace, true_count_binned) [4-tuple]
        - "exact": (player_total, dealer_upcard, usable_ace, remaining_cards_tuple) [4-tuple]
    allow_double : bool
        Whether the DOUBLE action (2) is supported (default False for M1 compatibility;
        make_environment sets True for M2). Pays +-2x the bet.
    enable_bet_step : bool
        If True, hand starts in a "bet" phase before cards are dealt so agent can size bet
        based purely on count information. If False (default), bet is 1.0 and cards deal immediately on reset().
    allowed_bets : list[float | int] | None
        List of allowed bet amounts when enable_bet_step is True (default [1.0, 2.0, 3.0, 4.0, 5.0]).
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
        card_info: str = "none",
        allow_double: bool = False,
        enable_bet_step: bool = False,
        allowed_bets: Optional[list[float | int]] = None,
    ) -> None:
        super().__init__()

        if card_info not in ("none", "hilo", "exact"):
            raise ValueError(f"Invalid card_info='{card_info}'. Must be 'none', 'hilo', or 'exact'.")

        self.num_decks = num_decks
        self.reshuffle_every_hand = reshuffle_every_hand
        self.infinite_deck = infinite_deck
        self.sab = sab
        self.natural = natural
        self.penetration = penetration
        self.card_info = card_info
        self.allow_double = allow_double
        self.enable_bet_step = enable_bet_step
        self.allowed_bets = allowed_bets if allowed_bets is not None else [1, 2, 3, 4, 5]

        # Action space: STAND=0, HIT=1, DOUBLE=2 (if allow_double else 2 actions)
        num_actions = 3 if self.allow_double else 2
        if _HAS_GYM:
            self.action_space = spaces.Discrete(num_actions)
            # Define observation space according to card_info level
            if self.card_info == "none":
                self.observation_space = spaces.Tuple(
                    (spaces.Discrete(32), spaces.Discrete(11), spaces.Discrete(2))
                )
            elif self.card_info == "hilo":
                # true_count_binned in range [-6, +6] -> 13 bins mapped to discrete 0..12 or box
                self.observation_space = spaces.Tuple(
                    (spaces.Discrete(32), spaces.Discrete(11), spaces.Discrete(2), spaces.Discrete(13))
                )
            else:  # exact
                # 10 ranks remaining counts
                self.observation_space = spaces.Tuple(
                    (
                        spaces.Discrete(32),
                        spaces.Discrete(11),
                        spaces.Discrete(2),
                        spaces.Tuple(tuple(spaces.Discrete(16 * self.num_decks + 1) for _ in range(10))),
                    )
                )
        else:
            self.action_space = spaces.Discrete(num_actions)

        # Random number generator & card shoe
        self.np_random: np.random.Generator = np.random.default_rng(seed)
        self.shoe = Shoe(
            num_decks=num_decks,
            reshuffle_every_hand=reshuffle_every_hand,
            infinite_deck=infinite_deck,
            penetration=penetration,
            rng=self.np_random,
        )

        # Game state
        self.player_hand: list[int] = []
        self.dealer_hand: list[int] = []
        self._dealer_hole_card_revealed: bool = True
        self.current_bet: float = 1.0
        self.phase: str = "play"  # "bet" or "play"

    # ------------------------------------------------------------------
    # Internal state & observation helpers
    # ------------------------------------------------------------------

    def _get_count_feature(self) -> int | tuple[int, ...] | None:
        """Return the extra observation element corresponding to card_info."""
        if self.card_info == "none":
            return None
        elif self.card_info == "hilo":
            return self.shoe.true_count_binned
        else:  # "exact"
            return self.shoe.remaining_cards_tuple

    def _get_obs(self) -> tuple:
        """Return observation tuple based on current phase and card_info setting."""
        if self.phase == "bet":
            # Cards not dealt yet
            pt, duc, ua = 0, 0, 0
        else:
            pt, ua = hand_value(self.player_hand)
            duc = self.dealer_hand[0] if self.dealer_hand else 0

        base_obs = (int(pt), int(duc), int(ua))
        count_feature = self._get_count_feature()
        if count_feature is None:
            return base_obs
        return base_obs + (count_feature,)

    def _get_legal_actions(self) -> list[int]:
        """Return list of valid actions for the current state."""
        if self.phase == "bet":
            return [int(b) for b in self.allowed_bets]
        return get_legal_actions(self.player_hand, allow_double=self.allow_double)

    def _get_action_mask(self) -> list[int]:
        """Binary mask of valid actions [STAND, HIT, DOUBLE]."""
        mask = [0, 0, 0]
        for a in self._get_legal_actions():
            if a < 3:
                mask[a] = 1
        return mask if self.allow_double else mask[:2]

    def _get_info(self) -> dict:
        """Construct comprehensive diagnostic and RL training info dictionary."""
        legal = self._get_legal_actions()
        return {
            "player_hand": list(self.player_hand),
            "dealer_upcard": self.dealer_hand[0] if self.dealer_hand else 0,
            "dealer_hole_card_revealed": self._dealer_hole_card_revealed,
            "legal_actions": legal,
            "action_mask": self._get_action_mask(),
            "phase": self.phase,
            "current_bet": float(self.current_bet),
            "running_count": int(self.shoe.running_count),
            "true_count": float(self.shoe.true_count),
            "true_count_binned": int(self.shoe.true_count_binned),
            "cards_remaining": int(self.shoe.cards_remaining) if not self.infinite_deck else 9999,
            "penetration": float(self.shoe.penetration_ratio),
        }

    def _draw_card(self, visible: bool = True) -> int:
        """Draw one card from the shoe."""
        return self.shoe.draw(visible=visible)

    def _deal_opening_cards(self) -> None:
        """
        Deal 2 cards to player (both face up) and 2 cards to dealer
        (1 upcard face up, 1 hole card face down).
        The dealer's hole card is not counted until turned over.
        """
        self.player_hand = [self._draw_card(visible=True), self._draw_card(visible=True)]
        upcard = self._draw_card(visible=True)
        hole_card = self._draw_card(visible=False)
        self.dealer_hand = [upcard, hole_card]
        self._dealer_hole_card_revealed = False

    def _reveal_dealer_hole_card(self) -> None:
        """Turn over and count the dealer's face-down hole card if not already revealed."""
        if not self._dealer_hole_card_revealed and len(self.dealer_hand) >= 2:
            self.shoe.reveal_card(self.dealer_hand[1])
            self._dealer_hole_card_revealed = True

    # ------------------------------------------------------------------
    # Gymnasium API: reset
    # ------------------------------------------------------------------

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[dict] = None,
    ) -> tuple[tuple, dict]:
        """
        Start a new hand / episode.

        If `enable_bet_step=True`, enters 'bet' phase where cards are not yet dealt
        so agent observes the count and places its bet on the next step().
        If `enable_bet_step=False` (default), bet is 1.0 and cards are dealt immediately.
        """
        if seed is not None:
            self.np_random = np.random.default_rng(seed)
            self.shoe.set_rng(self.np_random)

        # If previous hand ended abnormally before hole card was revealed, reveal it now
        if not self._dealer_hole_card_revealed and len(self.dealer_hand) >= 2:
            self._reveal_dealer_hole_card()

        # Shoe preparation (reshuffle if needed)
        self.shoe.on_hand_start()

        self.current_bet = 1.0
        self.player_hand = []
        self.dealer_hand = []
        self._dealer_hole_card_revealed = True

        if self.enable_bet_step:
            self.phase = "bet"
        else:
            self.phase = "play"
            self._deal_opening_cards()

        obs = self._get_obs()
        info = self._get_info()
        return obs, info

    # ------------------------------------------------------------------
    # Gymnasium API: step
    # ------------------------------------------------------------------

    def step(
        self, action: int | float
    ) -> tuple[tuple, float, bool, bool, dict]:
        """
        Execute an action.

        Phases:
        - In 'bet' phase (when enable_bet_step=True):
          `action` specifies the bet amount. Cards are dealt, phase shifts to 'play',
          and reward is 0.0 with terminated=False.
        - In 'play' phase:
          `action` is 0 (STAND), 1 (HIT), or 2 (DOUBLE).
        """
        # ---- PHASE 1: BETTING STEP -------------------------------------
        if self.phase == "bet":
            bet = float(action)
            self.current_bet = bet
            self.phase = "play"
            self._deal_opening_cards()

            obs = self._get_obs()
            info = self._get_info()
            return obs, 0.0, False, False, info

        # ---- PHASE 2: PLAYING ACTIONS ----------------------------------
        action = int(action)
        legal_actions = self._get_legal_actions()

        if action not in legal_actions:
            raise ValueError(
                f"Invalid action {action}. Legal actions in this state are {legal_actions} "
                f"({[ACTION_NAMES.get(a, str(a)) for a in legal_actions]}). "
                f"Note: DOUBLE (2) is only permitted on the opening 2-card hand."
            )

        # ---- ACTION 1: HIT ---------------------------------------------
        if action == ACTION_HIT:
            self.player_hand.append(self._draw_card(visible=True))
            player_total, usable_ace = hand_value(self.player_hand)

            if player_total > 21:
                # Player busts: episode ends immediately, dealer turns over hole card
                self._reveal_dealer_hole_card()
                info = self._get_info()
                info.update({
                    "dealer_hand": list(self.dealer_hand),
                    "dealer_total": None,
                    "outcome": "loss",
                })
                obs = self._get_obs()
                reward = -1.0 * self.current_bet
                return obs, float(reward), True, False, info

            # Hand continues: dealer hole card remains hidden
            obs = self._get_obs()
            info = self._get_info()
            return obs, 0.0, False, False, info

        # ---- ACTION 2: DOUBLE ------------------------------------------
        if action == ACTION_DOUBLE:
            # DOUBLE doubles the current bet, draws exactly 1 card, then ends turn
            self.current_bet *= 2.0
            self.player_hand.append(self._draw_card(visible=True))
            player_total, player_usable_ace = hand_value(self.player_hand)

            if player_total > 21:
                # Busted on double -> lose double bet, dealer turns over hole card
                self._reveal_dealer_hole_card()
                info = self._get_info()
                info.update({
                    "dealer_hand": list(self.dealer_hand),
                    "dealer_total": None,
                    "outcome": "loss",
                })
                obs = self._get_obs()
                reward = -1.0 * self.current_bet
                return obs, float(reward), True, False, info

            # Player did not bust: dealer turns over hole card and plays out hand
            self._reveal_dealer_hole_card()
            dealer_total, _ = play_dealer_turn(self.dealer_hand, self._draw_card)
            reward = compute_reward(
                self.player_hand,
                self.dealer_hand,
                player_total,
                dealer_total,
                sab=self.sab,
                bet=self.current_bet,
                natural=self.natural,
            )
            obs = self._get_obs()
            info = self._get_info()
            info.update({
                "dealer_hand": list(self.dealer_hand),
                "dealer_total": int(dealer_total),
                "outcome": determine_outcome(reward),
            })
            return obs, float(reward), True, False, info

        # ---- ACTION 0: STAND -------------------------------------------
        # Dealer turn: turns over hole card, draws until total >= 17 (stands on soft 17)
        self._reveal_dealer_hole_card()
        dealer_total, _ = play_dealer_turn(self.dealer_hand, self._draw_card)
        player_total, player_usable_ace = hand_value(self.player_hand)

        reward = compute_reward(
            self.player_hand,
            self.dealer_hand,
            player_total,
            dealer_total,
            sab=self.sab,
            bet=self.current_bet,
            natural=self.natural,
        )

        obs = self._get_obs()
        info = self._get_info()
        info.update({
            "dealer_hand": list(self.dealer_hand),
            "dealer_total": int(dealer_total),
            "outcome": determine_outcome(reward),
        })
        return obs, float(reward), True, False, info

    # ------------------------------------------------------------------
    # Rendering & Cleanup
    # ------------------------------------------------------------------

    def render(self) -> str:
        """Return an ANSI text view of current hand states and count information."""
        pt, ua = hand_value(self.player_hand) if self.player_hand else (0, False)
        dealer_upcard = self.dealer_hand[0] if self.dealer_hand else "?"
        lines = [
            f"  Phase       : {self.phase.upper()}",
            f"  Player hand : {hand_to_str(self.player_hand)} -> total = {pt}" + (" (usable ace)" if ua else ""),
            f"  Dealer upcard: {card_to_str(dealer_upcard) if isinstance(dealer_upcard, int) else dealer_upcard} (hole hidden)",
            f"  Current bet : {self.current_bet:.1f} units",
            f"  Hi-Lo Count : Running={self.shoe.running_count:+d}, True={self.shoe.true_count:+.2f} (bin={self.shoe.true_count_binned:+d})",
            f"  Shoe Status : {self.shoe.cards_remaining} cards remaining ({self.shoe.penetration_ratio*100:.1f}% dealt)",
        ]
        return "\n".join(lines)

    def close(self) -> None:
        pass
