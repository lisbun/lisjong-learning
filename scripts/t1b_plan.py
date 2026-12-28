"""lisjong-project #155 T1 stage B: what was fixed before any log is read (ticket v2).

Stdlib only. Orders, limits, the time estimate and the names of the models.
"""

from dataclasses import dataclass
from hashlib import sha256

HOLDOUT_SALT = "lisjong-155-t1b-holdout-v1"
REPLAY_SALT = "lisjong-155-t1b-replay-v1"
FIRST_SALT = "lisjong-155-t1b-first-v1"
BOOTSTRAP_SEED = "lisjong-155-t1b-bootstrap-v1"
# The one seat that is asked before the run, and what must differ there. Its position
# stays on the PC of the run; this is the SHA-256 of the file that names it.
SEAT_TARGET = "f6b3835f1c717e1b159386c1ffbb75106b3dfe3d5f803f48fba434f085bb02e3"
SEATS = 4
HEADS = ("turn", "response")
INITS = (0, 1, 2)
WIDTHS = (256, 1024)


@dataclass(frozen=True)
class Plan:
    """The fixed sizes. Only a synthetic fixture uses others."""

    tables: int = 140
    half_tables: int = 70
    select_tables: int = 36
    first_tables: int = 10
    replayed_seats: int = 40
    holdout: int = 20
    half_holdout: int = 10
    epochs: int = 20
    widths: tuple[int, ...] = WIDTHS
    min_opportunities: int = 1000
    min_tables: int = 50
    max_unresolved: tuple[int, int] = (5, 100)
    bootstrap_reps: int = 10_000


@dataclass(frozen=True)
class Limits:
    seconds: float = 8 * 3600
    reserve: float = 1.2
    memory_bytes: int = 12 << 30  # every process: launcher, step and teachers
    launcher_bytes: int = 256 << 20
    output_bytes: int = 20 * 10**9  # the output and the evidence together
    record_bytes: int = 1 << 20  # of these, kept free for the last records
    workers: int = 4

    def step_bytes(self, teacher_bytes: int) -> int:
        """What is left for a step beside its launcher and all the teachers."""
        return self.memory_bytes - self.launcher_bytes - self.workers * teacher_bytes


def _order(salt: str, *parts: object) -> bytes:
    return sha256("\0".join((salt, *map(str, parts))).encode()).digest()


def first_tables(games, count: int) -> list[str]:
    return sorted(games, key=lambda g: _order(FIRST_SALT, g))[:count]


def holdout(games, count: int) -> set[str]:
    return set(sorted(games, key=lambda g: _order(HOLDOUT_SALT, g))[:count])


def replayed(games, count: int) -> set[tuple[str, int]]:
    """The TRAIN seats that are asked twice."""
    seats = [(g, n) for g in games for n in range(SEATS)]
    return set(sorted(seats, key=lambda s: _order(REPLAY_SALT, *s))[:count])


def model_name(tables: int, width: int, init: int) -> str:
    return f"nn-{tables}-{width}-init-{init}"


def model_names(plan: Plan) -> list[str]:
    return [
        model_name(tables, width, init)
        for tables in (plan.tables, plan.half_tables)
        for width in plan.widths
        for init in INITS
    ]


LINEAR = "linear"


# -- time ------------------------------------------------------------------------------


@dataclass(frozen=True)
class Costs:
    """Wall seconds with four processes, measured on synthetic data of the same size.

    Everything but the teacher, on the PC of the run; see docs/t1b-teacher-b.md. All are
    per decision but `verify`; `epoch` is also per epoch, by head and width.
    """

    restore_decision: float
    encode_decision: float
    epoch: dict  # {"turn": {256: s, 1024: s}, "response": ...}
    linear: float
    rust_decision: float  # all the networks of one decision, in PyTorch and in Rust
    parent_decision: float
    verify: float  # the verdicts and the saved files, once


# `t1b_fixture measure`, the larger of two runs on 2026-12-26, rounded up.
COSTS = Costs(
    restore_decision=5.5e-4,
    encode_decision=7.5e-3,
    epoch={
        "turn": {256: 1.6e-5, 1024: 6e-5},
        "response": {256: 7.5e-6, 1024: 3e-5},
    },
    linear=7e-5,
    rust_decision=1.8e-3,
    parent_decision=2e-2,
    verify=60.0,
)


def learn_seconds(costs: Costs, decisions: dict, plan: Plan) -> float:
    """Restore twice, encode, every fit at full length, every refit, the comparison."""
    total = 2 * sum(decisions.values()) * costs.restore_decision
    share = (plan.tables + plan.half_tables) / plan.tables
    for head, n in decisions.items():
        total += n * (costs.encode_decision + costs.linear)
        total += n * plan.holdout / plan.tables * costs.rust_decision
        for width in plan.widths:
            # The holdout is scored after each epoch, so a selection costs a whole pass.
            passes = 2 * len(INITS) * plan.epochs * share
            total += n * passes * costs.epoch[head][width]
    return total


def select_seconds(costs: Costs, decisions: dict, plan: Plan) -> float:
    """Without the teacher. The decisions of SELECT are guessed from TRAIN."""
    share = plan.select_tables / plan.tables
    each = costs.encode_decision + costs.rust_decision + costs.parent_decision
    # Three replays: the seats of S2, all seats, and the decisions with the answers.
    each += 3 * costs.restore_decision
    return share * sum(decisions.values()) * each + costs.verify


def teacher_seconds(spent: float, asked: int, left: int) -> float:
    """`spent` real seconds for `asked` seats with the same number of workers."""
    if asked <= 0:
        raise ValueError("no seat was asked")
    return spent * left / asked


def remaining(
    stage: str, costs: Costs, decisions: dict, teacher: tuple[float, int], plan: Plan
) -> float:
    """What is left before `ask-rest`, `learn` or `select` starts.

    `teacher` is the time and number of the seats asked so far, replays included.
    """
    spent, asked = teacher
    select = SEATS * plan.select_tables
    every = SEATS * plan.tables + plan.replayed_seats + select
    left = {"ask-rest": every - asked, "learn": select, "select": select}[stage]
    total = teacher_seconds(spent, asked, left)
    total += select_seconds(costs, decisions, plan) + costs.verify
    if stage != "select":
        total += learn_seconds(costs, decisions, plan)
    return total


def may_start(used: float, left: float, limits: Limits) -> bool:
    return used + limits.reserve * left <= limits.seconds
