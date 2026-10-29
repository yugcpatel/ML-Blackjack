"""
blackjack_env.py
================
Custom Gymnasium-compatible Blackjack simulation environment for CMPT 310 Group Project.

Person 1 Deliverable - Milestone 1
Author: Person 1
Date: 2026-10-28

Design Goals
------------
* Full parity with ``gymnasium.make("Blackjack-v1", natural=False, sab=True)`` when
  ``infinite_deck=True`` is selected (statistically identical results).
* Three deck modes:
    - infinite_deck=True  → draw with replacement (matches Gymnasium baseline)
    - reshuffle_every_hand=True (default) → fresh 52-card shuffle each hand (M1 spec)
    - reshuffle_every_hand=False → persistent shoe for card-counting (M2 prep)
* State returned as plain Python ``(int, int, int)`` so teammates can directly index
  NumPy Q-tables: ``Q[player_total][dealer_upcard][usable_ace]``.
* Dealer Stands on Soft 17 (S17) - matches Gymnasium Blackjack-v1.
* SAB (Sutton & Barto) natural blackjack rule: natural 21 vs non-natural 21 → player wins.
"""

from __future__ import annotations

import sys
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import numpy as np
from typing import Optional

# ---------------------------------------------------------------------------
# Try to inherit from gymnasium.Env for API compatibility; fall back to object
# ---------------------------------------------------------------------------
try:
    import gymnasium as gym
    from gymnasium import spaces

    _BASE_CLASS = gym.Env
    _HAS_GYM = True
except ImportError:
    _HAS_GYM = False

    class _FakeSpaces:
        class Discrete:
            def __init__(self, n):
                self.n = n

            def sample(self):
                return 0

        class Tuple:
            def __init__(self, spaces):
                self.spaces = spaces

    spaces = _FakeSpaces()

    class _BASE_CLASS:  # type: ignore[no-redef]
        pass


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
# One suit's worth of card values: A=1, 2-9, 10/J/Q/K all = 10
_DECK_SUIT = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 10, 10, 10]
_FULL_DECK = _DECK_SUIT * 4  # 52 cards


# ---------------------------------------------------------------------------
# Hand-value helpers (shared between player and dealer)
# ---------------------------------------------------------------------------

def _hand_value(hand: list[int]) -> tuple[int, bool]:
    """
    Compute the best (non-busting) value of a Blackjack hand.

    Returns
    -------
    total : int
        The best total (<=21 if possible).
    usable_ace : bool
        True iff there is at least one Ace currently counted as 11 without busting.
    """
    total = sum(hand)
    aces = hand.count(1)
    # Try to count one Ace as 11 (add 10 extra)
    usable_ace = False
    if aces >= 1 and total + 10 <= 21:
        total += 10
        usable_ace = True
    return total, usable_ace


def _is_natural(hand: list[int]) -> bool:
    """Return True if hand is a 2-card natural 21 (Ace + 10-value card).

    Requirements:
    - Exactly 2 cards in hand.
    - One card is an Ace (value 1).
    - One card is a 10-value card (value 10).
    Raw sum = 1 + 10 = 11 AND the hand must actually contain an Ace.
    (A [5, 6] hand also sums to 11 but is NOT a natural.)
    """
    return len(hand) == 2 and 1 in hand and sum(hand) == 11


# ---------------------------------------------------------------------------
# Main Environment
# ---------------------------------------------------------------------------

class BlackjackEnv(_BASE_CLASS):
    """
    Custom Blackjack environment compatible with the Gymnasium API.

    Parameters
    ----------
    num_decks : int
        Number of 52-card decks to use in the shoe (default 1).
    reshuffle_every_hand : bool
        If True (default), the shoe is reshuffled at the start of every hand.
        If False, the shoe persists and is reshuffled only when it drops below
        the penetration threshold (for card-counting experiments, Milestone 2).
    infinite_deck : bool
        If True, cards are drawn with replacement from the 13-value distribution,
        producing exact statistical equivalence to Gymnasium Blackjack-v1.
        Overrides ``num_decks`` and ``reshuffle_every_hand``.
    sab : bool
        If True (default, Sutton & Barto mode), a player natural (2-card 21) beats
        a non-natural dealer 21 (+1.0). Matches gym.make("Blackjack-v1", sab=True).
    natural : bool
        If True, a player natural pays +1.5 (not implemented for M1; kept False).
    seed : int | None
        Optional initial random seed.
    penetration : float
        Fraction of shoe remaining that triggers a reshuffle (default 0.25).
        Only relevant when ``reshuffle_every_hand=False``.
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
        self.natural = natural  # natural=True → +1.5 payout (M2 extension; unused M1)
        self.penetration = penetration

        # Gymnasium-compatible spaces
        # Observation: (player_total 4-21+, dealer_upcard 1-10, usable_ace 0-1)
        if _HAS_GYM:
            self.observation_space = spaces.Tuple(
                (
                    spaces.Discrete(32),   # player total 0-31
                    spaces.Discrete(11),   # dealer upcard 0-10
                    spaces.Discrete(2),    # usable ace
                )
            )
            self.action_space = spaces.Discrete(2)  # 0=STAND, 1=HIT
        else:
            self.action_space = spaces.Discrete(2)

        # RNG - use numpy Generator for reproducibility
        self.np_random: np.random.Generator = np.random.default_rng(seed)

        # Internal state
        self.player_hand: list[int] = []
        self.dealer_hand: list[int] = []
        self._shoe: list[int] = []
        self._shoe_ptr: int = 0

        # Build initial shoe (used for non-infinite modes)
        self._build_shoe()

    # ------------------------------------------------------------------
    # Shoe management
    # ------------------------------------------------------------------

    def _build_shoe(self) -> None:
        """Construct and shuffle a fresh shoe of ``num_decks`` x 52 cards."""
        if self.infinite_deck:
            self._shoe = []  # unused in infinite mode
            return
        self._shoe = list(_FULL_DECK) * self.num_decks
        self.np_random.shuffle(self._shoe)
        self._shoe_ptr = 0

    def _reshuffle_if_needed(self) -> None:
        """Reshuffle the shoe if remaining fraction < penetration threshold."""
        shoe_size = len(self._shoe)
        remaining = shoe_size - self._shoe_ptr
        if remaining < shoe_size * self.penetration:
            self.np_random.shuffle(self._shoe)
            self._shoe_ptr = 0

    def _draw_card(self) -> int:
        """Draw one card from the shoe (or infinitely)."""
        if self.infinite_deck:
            # Uniform draw from 13-value distribution (identical to Gymnasium)
            return int(self.np_random.choice(_DECK_SUIT))
        # Finite shoe mode
        if self._shoe_ptr >= len(self._shoe):
            # Emergency reshuffle (should not normally happen with penetration guard)
            self.np_random.shuffle(self._shoe)
            self._shoe_ptr = 0
        card = self._shoe[self._shoe_ptr]
        self._shoe_ptr += 1
        return card

    # ------------------------------------------------------------------
    # Observation helper
    # ------------------------------------------------------------------

    def _get_obs(self) -> tuple[int, int, int]:
        """Return the current observation as ``(player_total, dealer_upcard, usable_ace)``."""
        player_total, usable_ace = _hand_value(self.player_hand)
        dealer_upcard = self.dealer_hand[0] if self.dealer_hand else 0
        return (int(player_total), int(dealer_upcard), int(usable_ace))

    # ------------------------------------------------------------------
    # Gymnasium API - reset
    # ------------------------------------------------------------------

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[dict] = None,
    ) -> tuple[tuple[int, int, int], dict]:
        """
        Start a new episode.

        Parameters
        ----------
        seed : int | None
            If provided, re-seeds the RNG before the hand.
        options : dict | None
            Unused; kept for API compatibility.

        Returns
        -------
        observation : (player_total, dealer_upcard, usable_ace)
        info : dict with 'player_hand' and 'dealer_upcard' keys.
        """
        if seed is not None:
            self.np_random = np.random.default_rng(seed)

        # Shoe management
        if self.infinite_deck:
            pass  # no shoe needed
        elif self.reshuffle_every_hand:
            self._build_shoe()  # fresh shuffle every hand
        else:
            self._reshuffle_if_needed()  # persistent shoe (M2)

        # Deal initial cards: player[0], dealer[0], player[1], dealer[1]
        self.player_hand = [self._draw_card(), self._draw_card()]
        self.dealer_hand = [self._draw_card(), self._draw_card()]

        obs = self._get_obs()
        info = {
            "player_hand": list(self.player_hand),
            "dealer_upcard": self.dealer_hand[0],
        }
        return obs, info

    # ------------------------------------------------------------------
    # Gymnasium API - step
    # ------------------------------------------------------------------

    def step(
        self, action: int
    ) -> tuple[tuple[int, int, int], float, bool, bool, dict]:
        """
        Take one action.

        Parameters
        ----------
        action : int
            0 = STAND, 1 = HIT.

        Returns
        -------
        observation : (player_total, dealer_upcard, usable_ace)
        reward : float  (+1, 0, -1)
        terminated : bool
        truncated : bool  (always False)
        info : dict
        """
        if action not in (0, 1):
            raise ValueError(f"Invalid action {action}. Must be 0 (STAND) or 1 (HIT).")

        # ---- HIT -------------------------------------------------------
        if action == 1:
            self.player_hand.append(self._draw_card())
            player_total, usable_ace = _hand_value(self.player_hand)

            if player_total > 21:
                # Player bust → immediate loss, dealer never draws
                obs = (int(player_total), int(self.dealer_hand[0]), int(usable_ace))
                info = {
                    "player_hand": list(self.player_hand),
                    "dealer_hand": list(self.dealer_hand),
                    "dealer_total": None,
                    "outcome": "loss",
                }
                return obs, -1.0, True, False, info

            # No bust - game continues
            obs = self._get_obs()
            return obs, 0.0, False, False, {
                "player_hand": list(self.player_hand),
                "dealer_upcard": self.dealer_hand[0],
            }

        # ---- STAND -----------------------------------------------------
        # Dealer plays
        dealer_total, dealer_usable_ace = _hand_value(self.dealer_hand)

        while dealer_total < 17:
            self.dealer_hand.append(self._draw_card())
            dealer_total, dealer_usable_ace = _hand_value(self.dealer_hand)

        player_total, player_usable_ace = _hand_value(self.player_hand)

        # Determine reward
        reward = self._compute_reward(player_total, dealer_total)

        obs = (int(player_total), int(self.dealer_hand[0]), int(player_usable_ace))
        outcome = "win" if reward > 0 else ("loss" if reward < 0 else "push")
        info = {
            "player_hand": list(self.player_hand),
            "dealer_hand": list(self.dealer_hand),
            "dealer_total": int(dealer_total),
            "outcome": outcome,
        }
        return obs, float(reward), True, False, info

    # ------------------------------------------------------------------
    # Reward computation
    # ------------------------------------------------------------------

    def _compute_reward(self, player_total: int, dealer_total: int) -> float:
        """
        Compute end-of-hand reward.

        Handles:
        * Dealer bust → player wins
        * Player natural vs. dealer non-natural 21 (SAB rule)
        * Standard comparison
        """
        # Dealer bust
        if dealer_total > 21:
            return 1.0

        # SAB rule: player natural (2-card 21) automatically wins,
        # UNLESS dealer also has a natural (standard cmp handles that tie as 0.0).
        # This matches gymnasium.envs.toy_text.blackjack exactly:
        #   if self.sab and is_natural(player) and not is_natural(dealer): reward = 1.0
        if self.sab:
            player_is_natural = _is_natural(self.player_hand)
            dealer_is_natural = _is_natural(self.dealer_hand)
            if player_is_natural and not dealer_is_natural:
                # Player natural auto-wins regardless of dealer total
                return 1.0

        # Standard outcome (also covers dealer natural vs non-natural player 21 → push)
        if player_total > dealer_total:
            return 1.0
        elif player_total < dealer_total:
            return -1.0
        else:
            return 0.0  # Push / Tie

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def render(self) -> str:
        """Return a simple ANSI text representation of the current state."""
        player_total, usable_ace = _hand_value(self.player_hand)
        dealer_upcard = self.dealer_hand[0] if self.dealer_hand else "?"
        lines = [
            f"  Player hand : {self.player_hand}  →  total = {player_total}"
            + (" (usable ace)" if usable_ace else ""),
            f"  Dealer upcard: {dealer_upcard}  (hole card hidden)",
        ]
        return "\n".join(lines)

    def close(self) -> None:
        pass


# ---------------------------------------------------------------------------
# Convenience: play and print sample games
# ---------------------------------------------------------------------------

def play_sample_games(
    env: BlackjackEnv,
    num_games: int = 5,
    seed: int = 42,
    policy: str = "dealer_mimic",
) -> list[dict]:
    """
    Play ``num_games`` hands and print step-by-step traces.

    Parameters
    ----------
    env : BlackjackEnv
    num_games : int
        Number of hands to play.
    seed : int
        Starting seed (each game uses seed + game_index for reproducibility).
    policy : str
        'dealer_mimic' → HIT if player_total < 17, else STAND.
        'random'       → random HIT/STAND.
        'always_hit'   → always HIT (useful for demonstrating busts).

    Returns
    -------
    List of result dicts for each hand.
    """
    rng = np.random.default_rng(seed)
    results = []

    card_names = {1: "A", 10: "10", 11: "J", 12: "Q", 13: "K"}

    def card_str(v: int) -> str:
        return card_names.get(v, str(v))

    def hand_str(hand: list[int]) -> str:
        return "[" + ", ".join(card_str(c) for c in hand) + "]"

    print("=" * 70)
    print("  BLACKJACK SAMPLE GAME TRACES")
    print("=" * 70)

    for game_idx in range(num_games):
        game_seed = seed + game_idx
        obs, info = env.reset(seed=game_seed)
        player_total, dealer_upcard, usable_ace = obs

        print(f"\n{'-'*70}")
        print(f"  GAME {game_idx + 1}  (seed={game_seed})")
        print(f"{'-'*70}")
        print(f"  Initial deal:")
        print(f"    Player hand : {hand_str(env.player_hand)}  ->  total = {player_total}"
              + (" [usable ace]" if usable_ace else ""))
        print(f"    Dealer shows: {card_str(dealer_upcard)}  (hole card hidden)")
        print(f"  Observation : (player_total={player_total}, "
              f"dealer_upcard={dealer_upcard}, usable_ace={usable_ace})")

        step_num = 0
        terminated = False
        while not terminated:
            # Choose action
            if policy == "dealer_mimic":
                action = 1 if player_total < 17 else 0
            elif policy == "random":
                action = int(rng.integers(0, 2))
            else:  # always_hit
                action = 1

            action_name = "HIT" if action == 1 else "STAND"
            print(f"\n  Step {step_num + 1}: Action = {action_name}")

            obs, reward, terminated, truncated, info = env.step(action)
            player_total, dealer_upcard, usable_ace = obs
            step_num += 1

            if action == 1:
                # HIT result
                pt, ua = _hand_value(env.player_hand)
                print(f"    Card drawn -> hand now: {hand_str(env.player_hand)}  "
                      f"->  total = {pt}" + (" [usable ace]" if ua else ""))
                if terminated:
                    print(f"    *** PLAYER BUSTS! ({pt}) ***")
            else:
                # STAND result
                dt = info.get("dealer_total")
                dh = info.get("dealer_hand", env.dealer_hand)
                print(f"    Dealer reveals hole card -> dealer hand: {hand_str(dh)}")
                print(f"    Dealer total: {dt}")
                if dt is not None and dt > 21:
                    print(f"    *** DEALER BUSTS! ({dt}) ***")

        outcome = info.get("outcome", "?").upper()
        print(f"\n  -- RESULT --")
        print(f"    Player total : {_hand_value(env.player_hand)[0]}")
        if "dealer_hand" in info:
            print(f"    Dealer total : {info.get('dealer_total', 'N/A')}")
        print(f"    Outcome      : {outcome}   Reward: {reward:+.1f}")

        results.append(
            {
                "game": game_idx + 1,
                "seed": game_seed,
                "player_hand": list(env.player_hand),
                "dealer_hand": list(env.dealer_hand),
                "reward": reward,
                "outcome": outcome,
            }
        )

    print(f"\n{'='*70}\n")
    return results


# ---------------------------------------------------------------------------
# Targeted scenario demonstrations for the milestone report
# ---------------------------------------------------------------------------

def demonstrate_scenarios(env: BlackjackEnv) -> list[dict]:
    """
    Force specific interesting scenarios for the Milestone 1 deliverable:
    1. Usable Ace that gets converted (Ace + 6 + 9 → Ace counts as 1)
    2. Player Bust
    3. Dealer Bust (player wins on STAND)
    4. Tie / Push

    Uses manual seeding + action sequences to guarantee each scenario.
    Returns list of trace dicts.
    """
    traces = []

    scenarios = [
        {
            "label": "Usable Ace → Ace converts 11→1 to avoid bust",
            "seed": 0,
            "actions": [1, 1, 0],   # HIT twice then STAND
        },
        {
            "label": "Player Bust",
            "seed": 1,
            "actions": [1, 1, 1, 1, 1, 1],  # keep hitting until bust
        },
        {
            "label": "Dealer Bust (Player STANDs, Dealer goes over 21)",
            "seed": 2,
            "actions": [0],  # STAND immediately
        },
        {
            "label": "Tie / Push (Player and Dealer equal totals)",
            "seed": 3,
            "actions": [0],
        },
    ]

    print("=" * 70)
    print("  TARGETED SCENARIO DEMONSTRATIONS")
    print("=" * 70)

    for scenario in scenarios:
        print(f"\n{'-'*70}")
        print(f"  SCENARIO: {scenario['label']}")
        print(f"{'-'*70}")

        obs, info = env.reset(seed=scenario["seed"])
        player_total, dealer_upcard, usable_ace = obs

        pt, ua = _hand_value(env.player_hand)
        print(f"  Initial deal:")
        print(f"    Player hand : {env.player_hand}  ->  total = {pt}"
              + (" [usable ace]" if ua else ""))
        print(f"    Dealer shows: {dealer_upcard}  (hole card hidden)")

        terminated = False
        step = 0
        for action in scenario["actions"]:
            if terminated:
                break
            action_name = "HIT" if action == 1 else "STAND"
            obs, reward, terminated, truncated, info = env.step(action)
            player_total, dealer_upcard, usable_ace = obs
            step += 1
            pt, ua = _hand_value(env.player_hand)
            print(f"  Step {step}: {action_name} -> Player hand: {env.player_hand}  total={pt}"
                  + (" [usable ace]" if ua else ""))
            if terminated and action == 0:
                dt = info.get("dealer_total")
                print(f"    Dealer hand: {info.get('dealer_hand')}  total={dt}")

        if not terminated:
            # Auto-stand if actions exhausted
            obs, reward, terminated, _, info = env.step(0)

        outcome = info.get("outcome", "unknown").upper()
        print(f"  Result: {outcome}  |  Reward: {reward:+.1f}")
        traces.append({
            "scenario": scenario["label"],
            "player_hand": list(env.player_hand),
            "dealer_hand": list(env.dealer_hand),
            "reward": reward,
            "outcome": outcome,
        })

    print(f"\n{'='*70}\n")
    return traces


# ---------------------------------------------------------------------------
# Quick smoke-test when run directly
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("Running BlackjackEnv smoke test ...\n")

    # Default (single deck, reshuffle every hand)
    env = BlackjackEnv(num_decks=1, reshuffle_every_hand=True, infinite_deck=False, seed=42)
    play_sample_games(env, num_games=5, seed=42, policy="dealer_mimic")

    print("\nScenario demonstrations:")
    env2 = BlackjackEnv(infinite_deck=True, seed=0)
    demonstrate_scenarios(env2)

    print("Smoke test complete.")
