"""The command line: ``python -m shoplearn train | evaluate | compare``.

Every error the user can cause ends with a short message on stderr and a non-zero exit code,
never with a Python traceback. ``--out`` is written only when everything went well.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys

import numpy as np

import lab08_core as core
from shoplearn import checkpoint
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update
from shoplearn.training import (DEFAULT_ALPHA, DEFAULT_EPSILON, DEFAULT_HALF_LIFE, GAMMA,
                                Settings, new_training, train)


class UsageError(Exception):
    """A wrong argument or a resume that does not match the checkpoint."""


# --- argument types: each one checks the allowed range -------------------------------------

def _int_at_least(low: int):
    def parse(text: str) -> int:
        try:
            value = int(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"'{text}' is not a whole number") from None
        if value < low:
            raise argparse.ArgumentTypeError(f"must be {low} or more, got {value}")
        return value
    return parse


def _float(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"'{text}' is not a number") from None
    if math.isnan(value):
        raise argparse.ArgumentTypeError("nan is not allowed")
    return value


def alpha_type(text: str) -> float:
    value = _float(text)
    if not 0.0 < value <= 1.0:
        raise argparse.ArgumentTypeError(f"must be in (0, 1], got {text}")
    return value


def half_life_type(text: str) -> float:
    value = _float(text)
    if not value > 0.0:
        raise argparse.ArgumentTypeError(f"must be more than 0 (or 'inf'), got {text}")
    return value


def epsilon_type(text: str) -> float:
    value = _float(text)
    if not 0.0 <= value <= 1.0:
        raise argparse.ArgumentTypeError(f"must be in [0, 1], got {text}")
    return value


class _Parser(argparse.ArgumentParser):
    """argparse, but errors are one short line and exit code 2."""

    def error(self, message: str):  # type: ignore[override]
        self.exit(2, f"{self.prog}: error: {message}\n(try '{self.prog} --help')\n")


def build_parser() -> argparse.ArgumentParser:
    parser = _Parser(prog="python -m shoplearn",
                     description="Learn to run the Lab 07 shop with Q-learning, stop, and go on.")
    sub = parser.add_subparsers(dest="command", required=True, parser_class=_Parser)

    t = sub.add_parser("train", help="train (or continue training) and save a checkpoint")
    t.add_argument("--fee", type=_int_at_least(0), required=True, help="delivery fee, integer >= 0")
    t.add_argument("--days", type=_int_at_least(1), required=True, help="days to train in this run")
    t.add_argument("--seed", type=_int_at_least(0), required=True, help="seed, integer >= 0")
    t.add_argument("--out", required=True, help="checkpoint file to write")
    t.add_argument("--resume", help="checkpoint file to continue from")
    t.add_argument("--alpha", type=alpha_type, help=f"first step size in (0, 1], default {DEFAULT_ALPHA}")
    t.add_argument("--half-life", type=half_life_type,
                   help=f"step-size half-life in visits, > 0 or inf, default {DEFAULT_HALF_LIFE:g}")
    t.add_argument("--epsilon", type=epsilon_type, help=f"exploration in [0, 1], default {DEFAULT_EPSILON}")

    e = sub.add_parser("evaluate", help="print how good a saved policy is, as JSON")
    e.add_argument("file", help="checkpoint file")

    c = sub.add_parser("compare", help="run the three routes of Lab 07, print JSON")
    c.add_argument("--fee", type=_int_at_least(0), required=True, help="delivery fee, integer >= 0")
    c.add_argument("--days", type=_int_at_least(1), required=True, help="Q-learning days per seed")
    c.add_argument("--n-seeds", type=_int_at_least(2), required=True, help="number of seeds, >= 2")
    return parser


# --- the three commands -------------------------------------------------------------------

def cmd_train(args: argparse.Namespace) -> None:
    if args.resume is None:
        state = new_training(Settings(
            fee=args.fee, seed=args.seed,
            alpha=DEFAULT_ALPHA if args.alpha is None else args.alpha,
            half_life=DEFAULT_HALF_LIFE if args.half_life is None else args.half_life,
            epsilon=DEFAULT_EPSILON if args.epsilon is None else args.epsilon))
    else:
        state = checkpoint.load(args.resume)
        saved = state.settings
        given = {"--fee": (args.fee, saved.fee), "--seed": (args.seed, saved.seed),
                 "--alpha": (args.alpha, saved.alpha),
                 "--half-life": (args.half_life, saved.half_life),
                 "--epsilon": (args.epsilon, saved.epsilon)}
        for name, (value, in_file) in given.items():
            if value is not None and value != in_file:
                raise UsageError(f"{name} {value:g} does not match the checkpoint ({in_file:g})")
    train(state, args.days)
    checkpoint.save(state, args.out)
    print(f"trained {args.days} days ({state.days_trained} in total), saved {args.out}",
          file=sys.stderr)


def q_sha256(q: np.ndarray) -> str:
    """The hash the README asks for."""
    return hashlib.sha256(np.ascontiguousarray(q, dtype="<f8").tobytes()).hexdigest()


def cmd_evaluate(args: argparse.Namespace) -> None:
    state = checkpoint.load(args.file)
    params = state.settings.params()
    mask = core.legal_mask(params)
    policy = core.greedy_policy(state.q, mask)
    score = core.score_policy(params, policy, GAMMA)
    optimum = core.run_value_iteration(params, GAMMA, bellman_backup).score
    result = {
        "days_trained": state.days_trained,
        "fee": state.settings.fee,
        "seed": state.settings.seed,
        "alpha": state.settings.alpha,
        "half_life": state.settings.half_life if math.isfinite(state.settings.half_life) else "inf",
        "epsilon": state.settings.epsilon,
        "score": score,
        "optimum": optimum,
        "regret": optimum - score,
        "policy": [int(a) for a in policy.probs.argmax(axis=1)],
        "policy_in_words": core.describe_policy(policy),
        "q_sha256": q_sha256(state.q),
    }
    print(json.dumps(result))


def cmd_compare(args: argparse.Namespace) -> None:
    params = core.ShopParams(order_fixed_cost=args.fee)
    cmp = core.compare_strategies(params, GAMMA, backup=bellman_backup,
                                  choose_action=epsilon_greedy, update=q_update,
                                  q_steps=args.days, seeds=tuple(range(args.n_seeds)))
    routes = [{"route": r["route"], "runs": r["runs"], "regret_mean": r["regret_mean"],
               "score_mean": r["score_mean"], "score_sd": r["score_sd"]} for r in cmp.rows()]
    print(json.dumps({"fee": args.fee, "days": args.days, "n_seeds": args.n_seeds,
                      "optimum": cmp.optimum, "routes": routes}))


COMMANDS = {"train": cmd_train, "evaluate": cmd_evaluate, "compare": cmd_compare}


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        COMMANDS[args.command](args)
    except (checkpoint.CheckpointError, UsageError) as exc:
        print(f"shoplearn: error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("shoplearn: stopped by the user, nothing was saved", file=sys.stderr)
        return 130
    return 0
