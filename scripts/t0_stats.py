"""lisjong-project #155 T0: what the per-game records say. Pure functions, no replay.

`verify` recomputes everything here from the two record files. The rules were fixed
before any game was measured; see docs/t0-restore-cost.md.
"""

from collections import Counter
from dataclasses import dataclass
from math import ceil
from statistics import median

AMBIGUOUS_PASS = "ambiguous_pass_after_competing_claim"
# A pass whose choice is unknown can only hide one of these.
RESPONSES = ("chi", "pon", "daiminkan", "ron")
FAMILIES = (
    "discard",
    "reach",
    *RESPONSES,
    "ankan",
    "kakan",
    "tsumo",
    "kyuushu_kyuuhai",
)
CLOCKS = ("wall", "cpu")
SELECTED, KNOWN, OTHER = "selected_for", "other_seat_of_a_teacher", "other_bot"
FAST, SLOW, HOLD = "within_limit", "over_limit", "hold"


@dataclass(frozen=True)
class Rule:
    """Screening values, not proofs of accuracy, strength or power."""

    min_opportunities: int = 1000
    min_games: int = 50
    max_unknown: float = 0.05
    # 2026-12-13: exposed seats of the four teachers (lisjong-project #154), not usable
    # seats. The numbers of games are the two extremes for 1,965 seats: scenarios only.
    day_seats: int = 1965
    day_games: tuple[int, int] = (492, 1965)
    limit_hours: float = 8.0
    # Each half of the games must give both projections within this share of the whole's.
    max_half_deviation: float = 0.2


# -- cost ------------------------------------------------------------------------------


def _spread(values: list) -> dict:
    ordered = sorted(values)
    return {
        "median": median(ordered),
        "p95": ordered[ceil(0.95 * len(ordered)) - 1],  # nearest rank
        "max": ordered[-1],
        "sum": sum(ordered),
    }


def _fit(pairs: list, clock: str) -> dict | None:
    """materialize seconds = f per game + v per decision, from the two totals."""
    a, b = [sum(r["materialize"][clock] for r in side) for side in zip(*pairs)]
    n, m = [sum(r["opportunities"] for r in side) for side in zip(*pairs)]
    if m <= n:
        return None
    v = (b - a) / (m - n)
    return {"per_game": (a - v * n) / len(pairs), "per_decision": v}


def _hours(fit: dict, load: float, decisions: float, rule: Rule) -> list[float]:
    each = fit["per_game"] + load
    return [(g * each + decisions * fit["per_decision"]) / 3600 for g in rule.day_games]


def _stable(whole: list, halves: list, rule: Rule) -> bool:
    return all(
        abs(h - w) <= rule.max_half_deviation * w
        for half in halves
        for h, w in zip(half, whole, strict=True)
    )


def cost(a: list, b: list, rule: Rule) -> dict:
    """Both arms over the games that both restored, and the day scenarios.

    One decision is one opportunity of a target seat, forced ones included. Reading,
    checking and parsing a log (`load`) is taken from arm A, whose cache was cold.
    """
    pairs = [(x, y) for x, y in zip(a, b, strict=True) if y["supported"]]
    seats = sum(sum(s["category"] == SELECTED for s in x["seats"]) for x in a)
    decisions = rule.day_seats * sum(x["opportunities"] for x in a) / seats
    out = {
        "games": {"all": len(a), "both_arms": len(pairs)},
        "a_seats": seats,
        "a_decisions": sum(x["opportunities"] for x in a),
        "day_decisions": decisions,
        "clocks": {},
    }
    verdicts = set()
    for clock in CLOCKS:
        load = sum(x["load"][clock] for x in a) / len(a)
        fits = [_fit(p, clock) for p in (pairs, pairs[::2], pairs[1::2]) if p]
        ok = len(fits) == 3 and all(
            f is not None and f["per_decision"] > 0 and f["per_game"] >= 0 for f in fits
        )
        hours = [_hours(f, load, decisions, rule) if f else None for f in fits]
        stable = ok and _stable(hours[0], hours[1:], rule)
        if stable and hours[0][1] <= rule.limit_hours:
            verdicts.add(FAST)
        elif stable and hours[0][0] > rule.limit_hours:
            verdicts.add(SLOW)
        else:
            verdicts.add(HOLD)
        both = [[r["materialize"][clock] for r in side] for side in zip(*pairs)]
        out["clocks"][clock] = {
            "load_per_game": load,
            "fits": {
                k: v for k, v in zip(("whole", "even", "odd"), fits, strict=False)
            },
            "day_hours": {
                k: v for k, v in zip(("whole", "even", "odd"), hours, strict=False)
            },
            "stable": stable,
            "a": _spread(both[0]),
            "b": _spread(both[1]),
            "b_minus_a": _spread([y - x for x, y in zip(*both, strict=True)]),
        }
    out["verdict"] = verdicts.pop() if len(verdicts) == 1 else HOLD
    return out


# -- support of each action ------------------------------------------------------------


def _unknown(record: dict, family: str) -> int:
    """Decisions without a known choice that may have offered `family`.

    An ambiguous pass is always an answer to another seat; any other unresolved decision
    could have offered anything. The replay counts them per game, not per seat.
    """
    return sum(
        n
        for reason, n in record["unresolved"]
        if reason != AMBIGUOUS_PASS or family in RESPONSES
    )


def support(records: list, bots: set, rule: Rule) -> dict:
    """The selected seats of `bots` in arm A. One unknown counts once per game."""
    out = {}
    chosen = [
        (r, [s for s in r["seats"] if s["category"] == SELECTED and s["bot"] in bots])
        for r in records
    ]
    chosen = [(r, seats) for r, seats in chosen if seats]
    for family in FAMILIES:
        n = Counter()
        games = {"offered": set(), "selected": set(), "not_selected": set()}
        with_seat = 0
        for record, seats in chosen:
            n["unknown"] += _unknown(record, family)
            for s in seats:
                offered, selected = s["support"].get(family, (0, 0))
                n["forced"] += s["forced_by_family"].get(family, 0)
                with_seat += offered > 0
                for name, value in (
                    ("offered", offered),
                    ("selected", selected),
                    ("not_selected", offered - selected),
                ):
                    n[name] += value
                    if value:
                        games[name].add(record["game_id"])
        total = n["offered"] + n["unknown"]
        rate = n["unknown"] / total if total else None
        # Among discards the choice is which tile; "not selected" means nothing there.
        needed = ("offered",) if family == "discard" else ("selected", "not_selected")
        checks = {
            "opportunities": n["offered"] >= rule.min_opportunities,
            "games": all(len(games[k]) >= rule.min_games for k in needed),
            "unknown": rate is not None and rate <= rule.max_unknown,
        }
        out[family] = {
            **{k: n[k] for k in ("offered", "selected", "not_selected")},
            "forced": n["forced"],
            "unknown": n["unknown"],
            "max_unknown_rate": rate,
            "games": {k: len(v) for k, v in games.items()},
            "seats": with_seat,
            "checks": checks,
            "passes": all(checks.values()),
        }
    return out


def passes(records: list) -> dict:
    """How a declined response became known. The ambiguous ones stay unresolved."""
    seats = [s for r in records for s in r["seats"] if s["category"] == SELECTED]
    return {
        "explicit": sum(s["explicit_passes"] for s in seats),
        "confirmed_by_replay": sum(s["replayed_passes"] for s in seats),
        "ambiguous": sum(
            n
            for r in records
            for reason, n in r["unresolved"]
            if reason == AMBIGUOUS_PASS
        ),
    }


def population(records: list) -> dict:
    """Seats and decisions by category; a bot's operator is not its model version."""
    out = {}
    for name in (SELECTED, KNOWN, OTHER):
        seats = [s for r in records for s in r["seats"] if s["category"] == name]
        out[name] = {
            "seats": len(seats),
            "bots": len({s["bot"] for s in seats}),
            "decisions": sum(s["choices"] + s["forced"] for s in seats),
        }
    return out


def judge(a: list, b: list, half: set, teachers, rule: Rule) -> dict:
    """Everything `result.json` derives from the records."""
    groups = {
        "all_teachers": {bot for bot, _ in teachers},
        **{
            f"operator_{name}": {bot for bot, o in teachers if o == name}
            for name in sorted({o for _, o in teachers})
        },
        **{f"bot_{bot}": {bot} for bot, _ in teachers},
    }
    lost = Counter()
    for x in b:
        if not x["supported"]:
            lost.update(s["bot"] for s in x["seats"] if s["category"] == SELECTED)
    return {
        "cost": cost(a, b, rule),
        "support": {
            f"{size}_games": {
                name: support(records, bots, rule) for name, bots in groups.items()
            }
            for size, records in (
                (len(a), a),
                (len(half), [r for r in a if r["game_id"] in half]),
            )
        },
        "passes": passes(a),
        "population": {"a": population(a), "b_diagnostic_only": population(b)},
        "b_excluded": {
            "games": sum(not x["supported"] for x in b),
            "by_reason": dict(
                sorted(Counter(x["reason"] for x in b if not x["supported"]).items())
            ),
            "teacher_seats": {str(k): v for k, v in sorted(lost.items())},
        },
        "unresolved": {
            name: dict(
                sorted(
                    sum(
                        (Counter(dict(r["unresolved"])) for r in records), Counter()
                    ).items()
                )
            )
            for name, records in (("a", a), ("b", b))
        },
        "rounds": sum(r["rounds"] for r in a),
    }
