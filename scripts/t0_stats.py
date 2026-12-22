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


def _project(games: list, clock: str, rule: Rule) -> dict | None:
    """One group of (A, B) games on its own: the parts of the cost and the day hours.

    Reading, checking and parsing a log (`load`, from arm A, whose cache was cold) and the
    decisions of a seat come from every A of the group. materialize seconds = f per game
    + v per decision, from the two totals of the games that B restored too.
    """
    seats = sum(s["category"] == SELECTED for x, _ in games for s in x["seats"])
    pairs = [(x, y) for x, y in games if y["supported"]]
    n, m = [sum(p[k]["opportunities"] for p in pairs) for k in (0, 1)]
    if not seats or m <= n:
        return None
    a, b = [sum(p[k]["materialize"][clock] for p in pairs) for k in (0, 1)]
    v = (b - a) / (m - n)
    f = (a - v * n) / len(pairs)
    load = sum(x["load"][clock] for x, _ in games) / len(games)
    decisions = rule.day_seats * sum(x["opportunities"] for x, _ in games) / seats
    return {
        "load_per_game": load,
        "per_game": f,
        "per_decision": v,
        "day_decisions": decisions,
        "day_hours": [(g * (f + load) + decisions * v) / 3600 for g in rule.day_games],
    }


def _stable(groups: dict, rule: Rule) -> bool:
    """Both parts make sense everywhere and each half agrees with the whole at both ends."""
    if any(
        g is None or g["per_decision"] <= 0 or g["per_game"] < 0
        for g in groups.values()
    ):
        return False
    whole = groups["whole"]["day_hours"]
    return all(
        abs(h - w) <= rule.max_half_deviation * w
        for name in ("even", "odd")
        for h, w in zip(groups[name]["day_hours"], whole, strict=True)
    )


def cost(a: list, b: list, rule: Rule) -> dict:
    """Both arms over the games that both restored, and the day scenarios.

    One decision is one opportunity of a target seat, forced ones included. A half is every
    other game in the fixed order, set before exclusions: a game never changes its half.
    """
    games = list(zip(a, b, strict=True))
    pairs = [(x, y) for x, y in games if y["supported"]]
    halves = {"whole": games, "even": games[::2], "odd": games[1::2]}
    out = {
        "games": {"all": len(a), "both_arms": len(pairs)},
        "a_seats": sum(s["category"] == SELECTED for x in a for s in x["seats"]),
        "a_decisions": sum(x["opportunities"] for x in a),
        "clocks": {},
    }
    verdicts = set()
    for clock in CLOCKS:
        groups = {name: _project(g, clock, rule) for name, g in halves.items()}
        stable = _stable(groups, rule)
        low, high = groups["whole"]["day_hours"] if stable else (None, None)
        if stable and high <= rule.limit_hours:
            verdicts.add(FAST)
        elif stable and low > rule.limit_hours:
            verdicts.add(SLOW)
        else:
            verdicts.add(HOLD)
        both = [[p[k]["materialize"][clock] for p in pairs] for k in (0, 1)]
        out["clocks"][clock] = {
            "groups": groups,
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
    """Seats and decisions by category; a bot's operator is not its model version.

    A seat of an excluded game is a target without a measurement, not one of zero.
    """
    out = {}
    for name in (SELECTED, KNOWN, OTHER):
        seats = [(r, s) for r in records for s in r["seats"] if s["category"] == name]
        restored = [s for r, s in seats if r["supported"]]
        out[name] = {
            "target_seats": len(seats),
            "restored_seats": len(restored),
            "bots": len({s["bot"] for _, s in seats}),
            "decisions_of_restored": sum(s["choices"] + s["forced"] for s in restored),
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
