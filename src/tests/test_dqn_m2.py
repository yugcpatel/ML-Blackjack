import numpy as np
import pytest
import torch

from src.dqn.dqn_m2 import (
    DQNAgentM2,
    DQNConfigM2,
    PublicCardTracker,
    encode_state,
    evaluate,
    train,
)
from src.simulator import make_environment
from src.dqn.train_dqn_m2 import _summarize_runs, run_comparison


def _predeal_info(**overrides):
    info = {
        "phase": "bet",
        "running_count": 0,
        "cards_remaining": 312,
        "player_hand": [],
        "dealer_upcard": 0,
        "current_bet": 1.0,
        "legal_actions": [1, 2, 3, 4, 5],
    }
    info.update(overrides)
    return info


def test_hilo_tracker_ignores_the_simulators_hidden_card_count():
    tracker = PublicCardTracker("hilo", (0, 0, 0, 0), _predeal_info())
    leaked_observation = (9, 4, 0, 6)
    play_info = {
        "phase": "play",
        "running_count": 9,
        "cards_remaining": 308,
        "player_hand": [2, 3],
        "dealer_upcard": 4,
        "current_bet": 1.0,
        "legal_actions": [0, 1, 2],
    }

    corrected = tracker.observe(leaked_observation, play_info)

    assert corrected == (9, 4, 0, 1)


def test_exact_tracker_keeps_hole_card_unseen_until_hand_resolution():
    starting_counts = (24,) * 9 + (96,)
    tracker = PublicCardTracker(
        "exact",
        (0, 0, 0, starting_counts),
        _predeal_info(),
    )
    after_deal_info = {
        "phase": "play",
        "running_count": 2,
        "cards_remaining": 308,
        "player_hand": [2, 3],
        "dealer_upcard": 4,
        "current_bet": 1.0,
        "legal_actions": [0, 1, 2],
    }

    during_hand = tracker.observe((9, 4, 0, (0,) * 10), after_deal_info)
    assert during_hand[3][1] == 23
    assert during_hand[3][2] == 23
    assert during_hand[3][3] == 23
    assert during_hand[3][9] == 96

    terminal_info = {
        **after_deal_info,
        "dealer_hand": [4, 10],
        "legal_actions": [],
    }
    after_reveal = tracker.observe((9, 4, 0, (0,) * 10), terminal_info)
    assert after_reveal[3][9] == 95


def test_encoder_normalizes_each_card_information_level():
    assert encode_state((16, 10, 1), "none", "play", 2).shape == (5,)
    assert encode_state((16, 10, 1, -3), "hilo", "play", 2).shape == (6,)
    exact_state = encode_state((16, 10, 1, (12,) * 9 + (48,)), "exact", "play", 2)
    assert exact_state.shape == (15,)
    assert np.all(exact_state >= 0)
    assert np.all(exact_state <= 1)


def test_action_selection_masks_illegal_moves_and_maps_bets():
    agent = DQNAgentM2(input_size=5, seed=3)
    with torch.no_grad():
        agent.online.layers[-1].bias[:] = torch.tensor([0.0, 1.0, 99.0, 5.0, 2.0])
    assert agent.choose_action(
        np.zeros(5, dtype=np.float32), [0, 1], "play", np.random.default_rng(2)
    ) == 1
    assert agent.choose_action(
        np.zeros(5, dtype=np.float32), [1, 3], "bet", np.random.default_rng(2)
    ) == 3


def test_comparison_summary_uses_fixed_bet_for_existing_q_results():
    summary = _summarize_runs(
        [
            {"model": "q", "evaluation": {"average_reward": -0.1, "win_rate": 0.4,
                                          "loss_rate": 0.5, "tie_rate": 0.1,
                                          "double_rate": 0.2}},
            {"model": "q", "evaluation": {"average_reward": -0.2, "win_rate": 0.3,
                                          "loss_rate": 0.6, "tie_rate": 0.1,
                                          "double_rate": 0.1}},
        ]
    )
    assert summary["q"]["mean_average_reward"] == pytest.approx(-0.15)
    assert summary["q"]["ci95_across_training_seeds"] == pytest.approx(0.6353)
    assert summary["q"]["mean_bet"] == 1.0


@pytest.mark.parametrize("card_info", ["none", "hilo", "exact"])
def test_training_and_evaluation_smoke(card_info, tmp_path):
    env = make_environment(card_info=card_info, enable_bet_step=True, seed=4)
    config = DQNConfigM2(
        episodes=8,
        batch_size=4,
        replay_capacity=100,
        learning_starts=4,
        train_every=1,
        target_update=2,
        epsilon_decay_steps=20,
        seed=4,
        log_every=4,
    )

    agent, history = train(env, config)
    assert [row["episode"] for row in history] == [4, 8]
    assert any(parameter.grad is not None for parameter in agent.online.parameters())
    assert all(np.isfinite(row["mean_loss"]) for row in history)
    result = evaluate(env, agent, episodes=10, seed=14)
    assert result["episodes"] == 10
    assert result["wins"] + result["losses"] + result["ties"] == 10
    assert 1.0 <= result["average_bet"] <= 5.0

    checkpoint = tmp_path / f"{card_info}.pt"
    agent.save(checkpoint, {"card_info": card_info})
    loaded, metadata = DQNAgentM2.load(checkpoint)
    assert metadata == {"card_info": card_info}
    for parameter, loaded_parameter in zip(agent.online.parameters(), loaded.online.parameters()):
        np.testing.assert_array_equal(
            parameter.detach().cpu().numpy(),
            loaded_parameter.detach().cpu().numpy(),
        )
    env.close()


def test_training_count_agent_requires_predeal_state():
    env = make_environment(card_info="hilo", enable_bet_step=False, seed=1)
    with pytest.raises(ValueError, match="enable_bet_step"):
        train(env, DQNConfigM2(episodes=1))
    env.close()


def test_fixed_bet_dqn_can_train_without_bet_phase():
    env = make_environment(card_info="none", enable_bet_step=False, seed=2)
    agent, _ = train(
        env,
        DQNConfigM2(
            episodes=5,
            batch_size=4,
            replay_capacity=32,
            learning_starts=4,
            train_every=1,
            target_update=2,
            log_every=5,
        ),
    )
    result = evaluate(env, agent, episodes=5, seed=12)
    assert result["average_bet"] == 1.0
    env.close()


def test_train_dqn_m2_parallel_jobs_matches_sequential(tmp_path):
    from types import SimpleNamespace

    def make_args(out_dir, jobs):
        return SimpleNamespace(
            episodes=60,
            eval_episodes=20,
            train_seeds=[1, 2],
            eval_seeds=[11, 22],
            log_every=30,
            q_alpha=0.005,
            q_epsilon=0.1,
            models=["dqn_none_learned_bet"],
            skip_q=True,
            device="cpu",
            jobs=jobs,
            natural=False,
            output_dir=out_dir,
        )

    seq = run_comparison(make_args(tmp_path / "seq", jobs=1))
    par = run_comparison(make_args(tmp_path / "par", jobs=2))
    assert seq["summary"] == par["summary"]
    assert [r["evaluation"] for r in seq["runs"]] == [r["evaluation"] for r in par["runs"]]
