"""
src/validation/traces.py
========================
Game trace generators for sample hands and specific edge-case demonstrations.
"""

from __future__ import annotations

import sys
import os

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import numpy as np
from src.simulator.card import hand_to_str, card_to_str
from src.simulator.rules import hand_value, is_natural
from src.simulator.env import BlackjackEnv


def play_sample_games(
    env: BlackjackEnv,
    num_games: int = 5,
    seed: int = 42,
    policy: str = "dealer_mimic",
) -> list[dict]:
    """
    Play `num_games` hands and print clean console traces.

    Parameters
    ----------
    env : BlackjackEnv
    num_games : int
        Number of consecutive hands to play.
    seed : int
        Base random seed.
    policy : str
        'dealer_mimic' (default) or 'random'.

    Returns
    -------
    list of dict
        Record of each game trace.
    """
    rng = np.random.default_rng(seed)
    results = []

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
        print(f"    Player hand : {hand_to_str(env.player_hand)}  ->  total = {player_total}"
              + (" [usable ace]" if usable_ace else ""))
        print(f"    Dealer shows: {card_to_str(dealer_upcard)}  (hole card hidden)")
        print(f"  Observation : (player_total={player_total}, dealer_upcard={dealer_upcard}, usable_ace={usable_ace})")

        step_num = 0
        terminated = False
        while not terminated:
            if policy == "dealer_mimic":
                action = 1 if player_total < 17 else 0
            else:
                action = int(rng.integers(0, 2))

            action_name = "HIT" if action == 1 else "STAND"
            print(f"\n  Step {step_num + 1}: Action = {action_name}")

            obs, reward, terminated, truncated, info = env.step(action)
            player_total, dealer_upcard, usable_ace = obs
            step_num += 1

            if action == 1:
                pt, ua = hand_value(env.player_hand)
                print(f"    Card drawn -> hand now: {hand_to_str(env.player_hand)}  ->  total = {pt}"
                      + (" [usable ace]" if ua else ""))
                if terminated:
                    print(f"    *** PLAYER BUSTS! ({pt}) ***")
            else:
                dt = info.get("dealer_total")
                dh = info.get("dealer_hand", env.dealer_hand)
                print(f"    Dealer reveals hole card -> dealer hand: {hand_to_str(dh)}")
                print(f"    Dealer total: {dt}")
                if dt is not None and dt > 21:
                    print(f"    *** DEALER BUSTS! ({dt}) ***")

        outcome = info.get("outcome", "?").upper()
        print(f"\n  -- RESULT --")
        print(f"    Player total : {hand_value(env.player_hand)[0]}")
        if "dealer_hand" in info:
            print(f"    Dealer total : {info.get('dealer_total', 'N/A')}")
        print(f"    Outcome      : {outcome}   Reward: {reward:+.1f}")

        results.append({
            "game": game_idx + 1,
            "seed": game_seed,
            "player_hand": list(env.player_hand),
            "dealer_hand": list(env.dealer_hand),
            "reward": reward,
            "outcome": outcome,
        })

    print(f"\n{'='*70}\n")
    return results


def capture_example_traces() -> str:
    """
    Search and capture 5 verified scenario traces for reports:
    1. Natural Blackjack (SAB win vs 3-card 21)
    2. Usable Ace converts 11 -> 1
    3. Player Bust
    4. Dealer Bust
    5. Push / Tie
    """
    env = BlackjackEnv(infinite_deck=True, sab=True, seed=0)
    traces: dict[str, str] = {}

    for seed in range(10_000):
        if len(traces) == 5:
            break

        obs, _ = env.reset(seed=seed)
        pt, duc, ua = obs
        ph_initial = list(env.player_hand)
        dh_initial = list(env.dealer_hand)

        # 1. Natural win
        if "natural" not in traces and is_natural(ph_initial) and not is_natural(dh_initial):
            _, reward, _, _, info = env.step(0)
            if reward == 1.0:
                dt = info.get("dealer_total", "?")
                traces["natural"] = (
                    f"#### Scenario A: Natural Blackjack (Player Wins vs Non-Natural Dealer)\n"
                    f"- **Seed**: {seed}\n"
                    f"- **Player hand**: {ph_initial} -> total = 21 (Natural)\n"
                    f"- **Dealer upcard**: {duc}\n"
                    f"- **Action**: STAND\n"
                    f"- **Dealer hand**: {info.get('dealer_hand', dh_initial)} -> total = {dt}\n"
                    f"- **Outcome**: WIN  |  Reward: +1.0\n"
                    f"- **SAB Rule**: Player natural beats dealer non-natural 21"
                )
            continue

        # 2. Usable Ace conversion
        if "ace_convert" not in traces and ua == 1 and pt <= 14:
            obs2, r2, done2, _, _ = env.step(1)  # HIT
            pt2, _, ua2 = obs2
            if ua2 == 0 and not done2:
                _, r3, _, _, info3 = env.step(0)  # STAND
                dt = info3.get("dealer_total", "?")
                traces["ace_convert"] = (
                    f"#### Scenario B: Usable Ace Converts 11 -> 1\n"
                    f"- **Seed**: {seed}\n"
                    f"- **Initial hand**: {ph_initial} -> total = {pt} (Ace counted as 11, usable_ace=1)\n"
                    f"- **Dealer upcard**: {duc}\n"
                    f"- **Step 1 - HIT**: Drawn card -> hand = {env.player_hand} -> total = {pt2} (Ace now counted as 1, usable_ace=0)\n"
                    f"- **Step 2 - STAND**: Dealer plays to {dt}\n"
                    f"- **Dealer hand**: {info3.get('dealer_hand', dh_initial)}\n"
                    f"- **Outcome**: {info3.get('outcome','?').upper()}  |  Reward: {r3:+.1f}"
                )
            continue

        # 3. Player Bust
        if "player_bust" not in traces:
            done = False
            steps = []
            while not done:
                obs2, r2, done, _, _ = env.step(1)
                steps.append((list(env.player_hand), obs2[0], obs2[2]))
                if done and r2 == -1.0 and obs2[0] > 21:
                    step_lines = [
                        f"  - Step {i+1} HIT: hand={h} -> total={tot}" + (" [usable ace]" if u else "") + (" **BUST!**" if tot > 21 else "")
                        for i, (h, tot, u) in enumerate(steps)
                    ]
                    traces["player_bust"] = (
                        f"#### Scenario C: Player Bust\n"
                        f"- **Seed**: {seed}\n"
                        f"- **Initial hand**: {ph_initial} -> total = {pt}\n"
                        f"- **Dealer upcard**: {duc}\n"
                        f"- **Actions** (HIT until terminal):\n" + "\n".join(step_lines) + "\n"
                        f"- **Dealer does NOT draw** (busting immediately terminates)\n"
                        f"- **Outcome**: LOSS  |  Reward: -1.0"
                    )
            continue

        # 4. Dealer Bust
        if "dealer_bust" not in traces and pt >= 17:
            _, r2, _, _, info2 = env.step(0)
            if r2 == 1.0 and info2.get("dealer_total", 0) > 21:
                traces["dealer_bust"] = (
                    f"#### Scenario D: Dealer Bust (Player Wins)\n"
                    f"- **Seed**: {seed}\n"
                    f"- **Player hand**: {ph_initial} -> total = {pt}\n"
                    f"- **Dealer upcard**: {duc}\n"
                    f"- **Action**: STAND\n"
                    f"- **Dealer hand**: {info2.get('dealer_hand', [])} -> total = {info2['dealer_total']} (**BUST!**)\n"
                    f"- **Outcome**: WIN  |  Reward: +1.0"
                )
            continue

        # 5. Push / Tie
        if "push" not in traces and pt >= 17:
            _, r2, _, _, info2 = env.step(0)
            if r2 == 0.0:
                traces["push"] = (
                    f"#### Scenario E: Push / Tie\n"
                    f"- **Seed**: {seed}\n"
                    f"- **Player hand**: {ph_initial} -> total = {pt}\n"
                    f"- **Dealer upcard**: {duc}\n"
                    f"- **Action**: STAND\n"
                    f"- **Dealer hand**: {info2.get('dealer_hand', [])} -> total = {info2.get('dealer_total', '?')}\n"
                    f"- **Outcome**: PUSH  |  Reward: 0.0"
                )
            continue

    order = ["natural", "ace_convert", "player_bust", "dealer_bust", "push"]
    return "\n\n".join(traces[k] for k in order if k in traces)

