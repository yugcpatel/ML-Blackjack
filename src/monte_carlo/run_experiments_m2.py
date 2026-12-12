"""Train and evaluate supported Milestone 2 conditions on the team protocol."""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import asdict, dataclass
from functools import partial
from importlib.metadata import version
import json
from pathlib import Path
import platform
import statistics
from tempfile import NamedTemporaryFile

import numpy as np

from src.baseline_policies import dealer_mimic_policy
from src.monte_carlo.monte_carlo_m2 import (
    CARD_LEVELS,
    MonteCarloConfigM2,
    basic_strategy_action,
    play_hand,
    train as train_mc,
)
from src.q_learning import q_learning_m2
from src.simulator import ACTION_DOUBLE, ACTION_NAMES, make_environment

SEEDS = (42, 101, 2026, 777, 999)
EVAL_HANDS = 100_000
OUTPUT_DIR = Path("results/monte_carlo_m2")
RULES = dict(num_decks=6, reshuffle_every_hand=False, penetration=0.25, sab=True,
             natural=False, allow_double=True)
INFO_LEVELS = ("none", "hilo", "exact")
SUPPORTED_LEVELS = {
    "random": INFO_LEVELS,
    "dealer_mimic": INFO_LEVELS,
    "basic_strategy": INFO_LEVELS,
    "monte_carlo": CARD_LEVELS,
    "q_learning": CARD_LEVELS,
    "dqn": INFO_LEVELS,
}
COUNT_BLIND = {"random", "dealer_mimic", "basic_strategy"}
DECISION_FIELDS = (
    "player_total", "dealer_upcard", "usable_ace", "opening_decision",
    "true_count_bin", "reference_action", "chosen_action", "decisions",
)


@dataclass(frozen=True)
class Condition:
    agent: str
    card_info: str
    betting: str = "fixed"

    @property
    def name(self) -> str:
        return f"{self.agent}_{self.card_info}_{self.betting}"

    def environment(self, seed: int, natural: bool = False):
        # The count-aware DQN API requires a pre-deal step. A singleton legal
        # wager keeps those conditions at one unit while preserving its API.
        bet_step = self.betting != "fixed" or (
            self.agent == "dqn" and self.card_info != "none"
        )
        bets = [1] if self.betting == "fixed" else [1, 2, 3, 4, 5]
        return make_environment(
            **dict(RULES, natural=natural), card_info=self.card_info, enable_bet_step=bet_step,
            allowed_bets=bets,
            # The constructor shuffles before the first seeded reset. Separate
            # those RNG streams so the first two shoes do not repeat.
            seed=int(np.random.SeedSequence([seed, 1]).generate_state(1)[0]),
        )


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(value, handle, indent=2)
            handle.write("\n")
            handle.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def write_csv(path: Path, rows: Iterable[dict], fields: Sequence[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def evaluation_seed(seed: int) -> int:
    """Derive a separate deterministic evaluation shuffle for each agreed seed."""
    return int(np.random.SeedSequence([seed, 2]).generate_state(1)[0])


def q_learning_hilo_supported(seed: int) -> bool:
    """Recognize the current trainer's explicit rejection before starting the matrix."""
    condition = Condition("q_learning", "hilo")
    config = q_learning_m2.QLearningConfigM2(episodes=1, seed=seed)
    with condition.environment(seed) as env:
        try:
            q_learning_m2.train(env, config)
        except ValueError as error:
            if str(error) == "This version only supports card_info='none'.":
                return False
            raise
    return True


def evaluate_tabular(env, policy, hands: int, seed: int, bet_mode: str, deviations: bool):
    rng = np.random.default_rng(seed)
    wins = losses = ties = doubles = 0
    reward_sum = bet_sum = 0.0
    decisions: Counter[tuple] = Counter()

    def record(obs, legal, action):
        total, dealer, ace = obs[:3]
        count = int(obs[3]) if env.card_info == "hilo" else None
        reference = basic_strategy_action(obs, legal)
        decisions[total, dealer, int(ace), int(ACTION_DOUBLE in legal), count, reference, action] += 1

    for hand in range(hands):
        reward, bet, doubled = play_hand(
            env, policy, rng, seed=seed if hand == 0 else None, bet_mode=bet_mode,
            on_decision=record if deviations else None,
        )
        wins += reward > 0
        losses += reward < 0
        ties += reward == 0
        doubles += doubled
        reward_sum += reward
        bet_sum += bet
    return {
        "episodes": hands,
        "seed": seed,
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "win_rate": wins / hands,
        "loss_rate": losses / hands,
        "tie_rate": ties / hands,
        "double_rate": doubles / hands,
        "average_bet": bet_sum / hands,
        "average_reward": reward_sum / hands,
    }, [[*key, count] for key, count in decisions.items()]


def train_and_evaluate(condition: Condition, parameters: dict, run_dir: Path) -> dict:
    seed = parameters["seed"]
    eval_seed = evaluation_seed(seed)
    train_hands = parameters["training_hands"]
    eval_hands = parameters["evaluation_hands"]
    log_every = parameters["log_every"]
    natural = parameters["rules"]["natural"]
    agent_name = condition.agent
    history = []
    agent = None
    training_config = None

    if agent_name not in COUNT_BLIND:
        with condition.environment(seed, natural) as env:
            if agent_name == "monte_carlo":
                config = MonteCarloConfigM2(episodes=train_hands, seed=seed, log_every=log_every)
                agent, history = train_mc(env, config, condition.betting)
            elif agent_name == "q_learning":
                config = q_learning_m2.QLearningConfigM2(
                    episodes=train_hands, seed=seed, log_every=log_every,
                )
                agent, history = q_learning_m2.train(env, config)
            else:
                from src.dqn.dqn_m2 import DQNConfigM2, train

                config = DQNConfigM2(episodes=train_hands, seed=seed, log_every=log_every)
                agent, history = train(env, config, device=parameters["device"])

            training_config = asdict(config)
            suffix = "pt" if agent_name == "dqn" else "npz"
            agent.save(
                run_dir / f"{agent_name}_m2.{suffix}",
                {"experiment": parameters, "training": training_config},
            )
            write_csv(run_dir / "training_history.csv", history, list(history[0]))

    with condition.environment(eval_seed, natural) as env:
        if agent_name == "dqn":
            from src.dqn.dqn_m2 import evaluate

            results = evaluate(env, agent, episodes=eval_hands, seed=eval_seed)
            decisions = []
        else:
            def policy(obs, legal, rng):
                if agent_name == "monte_carlo":
                    return agent.greedy_action(obs, legal)
                if agent_name == "q_learning":
                    return agent.best_action(q_learning_m2.to_state(obs), legal)
                if agent_name == "basic_strategy":
                    return basic_strategy_action(obs, legal)
                if agent_name == "dealer_mimic":
                    return dealer_mimic_policy(obs[:3])
                return legal[int(rng.integers(len(legal)))]

            results, decisions = evaluate_tabular(
                env, policy, eval_hands, eval_seed, condition.betting,
                deviations=agent_name == "monte_carlo",
            )

    return {
        "parameters": parameters, "training": training_config,
        "evaluation": results, "monte_carlo_decisions": decisions,
    }


def run_seed(task: tuple[Condition, int], *, args) -> dict:
    condition, seed = task
    run_dir = args.output_dir / condition.name / f"seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "evaluation.json"
    train_hands = args.train_hands
    if condition.agent in COUNT_BLIND:
        train_hands = 0
    elif condition.agent == "dqn" and args.dqn_train_hands is not None:
        train_hands = args.dqn_train_hands
    parameters = {
        "protocol_version": 1, "condition": asdict(condition), "rules": dict(RULES, natural=args.natural), "seed": seed,
        "training_hands": train_hands,
        "evaluation_hands": args.eval_hands, "log_every": args.log_every,
        "device": args.device if condition.agent == "dqn" else "cpu",
    }
    decisions_path = run_dir / "decision_counts.csv"
    artifacts = [path]
    if train_hands:
        suffix = "pt" if condition.agent == "dqn" else "npz"
        artifacts.extend([run_dir / f"{condition.agent}_m2.{suffix}", run_dir / "training_history.csv"])
    if condition.agent == "monte_carlo":
        artifacts.append(decisions_path)
    if args.resume and all(artifact.is_file() for artifact in artifacts):
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved["parameters"] == parameters:
            saved["monte_carlo_decisions"] = []
            if condition.agent == "monte_carlo":
                with decisions_path.open(newline="", encoding="utf-8") as handle:
                    reader = csv.reader(handle)
                    next(reader)
                    saved["monte_carlo_decisions"] = [
                        [int(field) if field else None for field in row] for row in reader
                    ]
            print(f"Reusing {condition.name}, seed {seed}", flush=True)
            return saved
    path.unlink(missing_ok=True)
    print(f"Running {condition.name}, seed {seed}", flush=True)
    run = train_and_evaluate(condition, parameters, run_dir)
    decisions = run["monte_carlo_decisions"]
    if condition.agent == "monte_carlo":
        write_csv(
            decisions_path,
            (dict(zip(DECISION_FIELDS, row)) for row in decisions),
            DECISION_FIELDS,
        )
    write_json(path, {key: value for key, value in run.items() if key != "monte_carlo_decisions"})
    return run


def summarize(runs: list[dict]) -> list[dict]:
    metrics = ("average_reward", "win_rate", "loss_rate", "tie_rate", "double_rate", "average_bet")
    groups: dict[Condition, list[dict]] = {}
    for run in runs:
        condition = Condition(**run["parameters"]["condition"])
        groups.setdefault(condition, []).append(run["evaluation"])

    summaries = []
    for condition, evaluations in groups.items():
        n = len(evaluations)
        row = {**asdict(condition), "seed_count": n}
        for metric in metrics:
            values = [evaluation[metric] for evaluation in evaluations]
            mean = statistics.mean(values)
            half_width = 1.96 * statistics.stdev(values) / n**0.5 if n > 1 else None
            row[f"mean_{metric}"] = mean
            row[f"{metric}_ci95_half_width"] = half_width
            row[f"{metric}_ci95_low"] = mean - half_width if half_width is not None else None
            row[f"{metric}_ci95_high"] = mean + half_width if half_width is not None else None
        summaries.append(row)
    return summaries


def summarize_deviations(runs: list[dict]) -> tuple[list[dict], list[dict]]:
    """Pool held-out action counts and retain seed support for each deviation."""
    visits: Counter[tuple] = Counter()
    choices: Counter[tuple] = Counter()
    state_seeds: Counter[tuple] = Counter()
    contributing_seeds: Counter[tuple] = Counter()
    bin_visits: Counter[tuple] = Counter()
    bin_deviations: Counter[tuple] = Counter()
    for run in runs:
        name = Condition(**run["parameters"]["condition"]).name
        observed_states = set()
        observed_changes = set()
        for total, dealer, ace, opening, count, reference, action, frequency in run["monte_carlo_decisions"]:
            state = (name, total, dealer, ace, opening, count, reference)
            visits[state] += frequency
            observed_states.add(state)
            bin_visits[name, count] += frequency
            if action != reference:
                change = (*state, action)
                choices[change] += frequency
                observed_changes.add(change)
                bin_deviations[name, count] += frequency
        state_seeds.update(observed_states)
        contributing_seeds.update(observed_changes)

    rows = []
    for (name, total, dealer, ace, opening, count, reference, action), frequency in choices.most_common():
        state = (name, total, dealer, ace, opening, count, reference)
        rows.append({
            "condition": name, "player_total": total, "dealer_upcard": dealer, "usable_ace": ace,
            "opening_decision": opening, "true_count_bin": count, "reference": ACTION_NAMES[reference],
            "learned_action": ACTION_NAMES[action], "deviation_decisions": frequency,
            "state_decisions": visits[state], "deviation_fraction": frequency / visits[state],
            "seeds_observing_state": state_seeds[state],
            "seeds_with_deviation": contributing_seeds[(*state, action)],
        })
    bins = [
        {"condition": name, "true_count_bin": count, "decisions": frequency,
         "deviation_decisions": bin_deviations[name, count],
         "deviation_fraction": bin_deviations[name, count] / frequency}
        for (name, count), frequency in sorted(bin_visits.items())
    ]
    return rows, bins


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agents", nargs="+", choices=SUPPORTED_LEVELS, default=list(SUPPORTED_LEVELS))
    parser.add_argument("--card-info", nargs="+", choices=INFO_LEVELS, default=list(INFO_LEVELS))
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--train-hands", type=int, default=1_000_000)
    parser.add_argument("--dqn-train-hands", type=int, help="Override DQN's training budget.")
    parser.add_argument("--eval-hands", type=int, default=EVAL_HANDS)
    parser.add_argument("--log-every", type=int, default=50_000)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--fixed-only", action="store_true", help="Omit the separate MC Hi-Lo bet ramp.")
    parser.add_argument("--learned-dqn-bets", action="store_true", help="Also train DQN with variable wagers.")
    parser.add_argument("--resume", action="store_true", help="Reuse complete runs with matching settings.")
    parser.add_argument("--natural", action="store_true",
                        help="Pay 3:2 (1.5x) for a natural blackjack instead of 1:1.")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    if min(args.train_hands, args.eval_hands, args.log_every, args.jobs) < 1:
        parser.error("Hand counts, logging frequency, and jobs must be positive.")
    if args.dqn_train_hands is not None and args.dqn_train_hands < 1:
        parser.error("--dqn-train-hands must be positive.")
    if min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Seeds must be distinct nonnegative integers.")
    if args.device == "cuda" and args.jobs != 1:
        parser.error("Use one worker for CUDA runs.")
    if len(set(args.agents)) != len(args.agents) or len(set(args.card_info)) != len(args.card_info):
        parser.error("Select each agent and information level once.")

    conditions = []
    skipped = []
    for agent in args.agents:
        for level in args.card_info:
            if level not in SUPPORTED_LEVELS[agent]:
                skipped.append({"agent": agent, "card_info": level, "reason": "unsupported by agent"})
                continue
            if (
                agent == "q_learning" and level == "hilo"
                and not q_learning_hilo_supported(args.seeds[0])
            ):
                reason = "the current Q-learning trainer only supports card_info='none'"
                skipped.append({"agent": agent, "card_info": level, "reason": reason})
                print(f"Skipping Q-learning Hi-Lo because {reason}.", flush=True)
                continue
            conditions.append(Condition(agent, level))
            if agent == "monte_carlo" and level == "hilo" and not args.fixed_only:
                conditions.append(Condition(agent, level, "ramp"))
            if agent == "dqn" and args.learned_dqn_bets:
                conditions.append(Condition(agent, level, "learned"))
    if not conditions:
        parser.error("No supported conditions for the requested agents and information levels.")

    tasks = [(condition, seed) for condition in conditions for seed in args.seeds]
    run = partial(run_seed, args=args)
    if args.jobs == 1:
        runs = list(map(run, tasks))
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            runs = list(pool.map(run, tasks))

    summary = summarize(runs)
    deviations, by_bin = summarize_deviations(runs)
    rows = []
    for item in runs:
        evaluation = dict(item["evaluation"])
        evaluation.pop("ci95_per_hand", None)
        rows.append({
            **item["parameters"]["condition"],
            "protocol_seed": item["parameters"]["seed"],
            "training_hands": item["parameters"]["training_hands"],
            **evaluation,
        })
    write_csv(args.output_dir / "seed_results.csv", rows, list(rows[0]))
    write_csv(args.output_dir / "summary.csv", summary, list(summary[0]))
    write_csv(args.output_dir / "deviations.csv", deviations, [
        "condition", "player_total", "dealer_upcard", "usable_ace", "opening_decision",
        "true_count_bin", "reference", "learned_action", "deviation_decisions", "state_decisions",
        "deviation_fraction", "seeds_observing_state", "seeds_with_deviation",
    ])
    write_csv(args.output_dir / "deviations_by_count.csv", by_bin, [
        "condition", "true_count_bin", "decisions", "deviation_decisions", "deviation_fraction",
    ])
    software = {"python": platform.python_version(), "numpy": np.__version__}
    if "dqn" in args.agents:
        software["torch"] = version("torch")
    write_json(args.output_dir / "experiment_summary.json", {
        "rules": dict(RULES, natural=args.natural),
        "seeds": args.seeds,
        "evaluation_seed_derivation": "SeedSequence([training_seed, 2])",
        "train_hands": args.train_hands,
        "evaluation_hands": args.eval_hands,
        "training_hands_by_agent": {
            item["parameters"]["condition"]["agent"]: item["parameters"]["training_hands"]
            for item in runs
        },
        "software": software,
        "reward_unit": "base betting units per hand; wager size and DOUBLE scale the payout",
        "confidence_interval": "mean ± 1.96 × sample standard deviation / sqrt(number of seeds)",
        "count_blind_baselines": sorted(COUNT_BLIND),
        "skipped": skipped,
        "conditions": summary,
    })
    print(f"Reports saved in {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
