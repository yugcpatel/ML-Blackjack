"""
src/simulator/rules.py
======================
Blackjack rules, hand valuation, dealer drawing mechanics (Soft 17),
legal move evaluation, and reward computation with Sutton & Barto (SAB) natural blackjack handling.
"""

from __future__ import annotations

from typing import Callable

# Action Constants
ACTION_STAND = 0
ACTION_HIT = 1
ACTION_DOUBLE = 2

ACTION_NAMES = {
    ACTION_STAND: "STAND",
    ACTION_HIT: "HIT",
    ACTION_DOUBLE: "DOUBLE",
}


def hand_value(hand: list[int]) -> tuple[int, bool]:
    """
    Compute the best total of a Blackjack hand and whether an Ace is usable.

    An Ace counts as 11 if doing so does not cause the total to exceed 21.
    If multiple Aces are present, at most one can count as 11.

    Parameters
    ----------
    hand : list[int]
        List of card integers in the hand (e.g., [1, 10] or [1, 1, 5]).

    Returns
    -------
    total : int
        The highest valid total <= 21, or the minimal total if busting.
    usable_ace : bool
        True iff an Ace in the hand is currently counted as 11 without busting.
    """
    total = sum(hand)
    has_ace = 1 in hand

    # Attempt to treat one Ace as 11 (adds 10 to the sum)
    usable_ace = False
    if has_ace and total + 10 <= 21:
        total += 10
        usable_ace = True

    return total, usable_ace


def is_natural(hand: list[int]) -> bool:
    """
    Return True if the hand is a natural Blackjack (exactly 2 cards totaling 21).

    Requires exactly one Ace (1) and one 10-value card (10, J, Q, K).
    """
    return len(hand) == 2 and 1 in hand and sum(hand) == 11


def play_dealer_turn(dealer_hand: list[int], draw_fn: Callable[[], int]) -> tuple[int, bool]:
    """
    Execute the dealer's drawing strategy according to standard casino S17 rules:
    Dealer draws until hand total is >= 17 (stands on both hard and soft 17).

    Parameters
    ----------
    dealer_hand : list[int]
        The dealer's initial cards (upcard + hole card).
    draw_fn : Callable[[], int]
        Function providing the next drawn card from the shoe.

    Returns
    -------
    dealer_total : int
        Final total of the dealer hand.
    dealer_usable_ace : bool
        Whether dealer holds a usable ace in final hand.
    """
    total, usable = hand_value(dealer_hand)
    while total < 17:
        dealer_hand.append(draw_fn())
        total, usable = hand_value(dealer_hand)
    return total, usable


def compute_reward(
    player_hand: list[int],
    dealer_hand: list[int],
    player_total: int,
    dealer_total: int,
    sab: bool = True,
    bet: float = 1.0,
    natural: bool = False,
) -> float:
    """
    Compute end-of-hand reward (+1.0 win, -1.0 loss, 0.0 push) scaled by `bet`.

    If natural=True (casino 3:2 payout), a player natural against a dealer
    without a natural pays +1.5 * bet. This is checked first, so the 3:2
    payout applies even when the dealer goes on to bust. Two naturals push.

    Otherwise follows Sutton & Barto (sab=True, natural=False) rules matching Gymnasium:
    - If dealer busts (total > 21): player wins (+1.0 * bet).
    - If sab=True and player has a natural 21 while dealer has non-natural: player wins (+1.0 * bet).
    - If both have natural 21: push (0.0).
    - Otherwise, standard numeric total comparison.
    """
    # 0. Casino 3:2 payout for a natural (only when natural=True)
    if natural and is_natural(player_hand) and not is_natural(dealer_hand):
        return 1.5 * bet

    # 1. Dealer bust
    if dealer_total > 21:
        return 1.0 * bet

    # 2. Sutton & Barto natural rule (natural 21 beats 3+ card 21)
    if sab:
        player_nat = is_natural(player_hand)
        dealer_nat = is_natural(dealer_hand)
        if player_nat and not dealer_nat:
            return 1.0 * bet

    # 3. Standard total comparison
    if player_total > dealer_total:
        return 1.0 * bet
    elif player_total < dealer_total:
        return -1.0 * bet
    else:
        return 0.0


def determine_outcome(reward: float) -> str:
    """Map numeric reward to outcome label string ('win', 'loss', 'push')."""
    if reward > 0.0:
        return "win"
    elif reward < 0.0:
        return "loss"
    return "push"


def get_legal_actions(player_hand: list[int], allow_double: bool = True) -> list[int]:
    """
    Return list of legal actions given the current player hand.
    - STAND (0) and HIT (1) are always legal during play.
    - DOUBLE (2) is only legal on the opening 2-card hand.
    """
    if allow_double and len(player_hand) == 2:
        return [ACTION_STAND, ACTION_HIT, ACTION_DOUBLE]
    return [ACTION_STAND, ACTION_HIT]
