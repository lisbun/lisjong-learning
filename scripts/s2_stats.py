"""Issue #25 S2 statistics: pure functions of the SELECT rows and their predictions.

Every definition was fixed before any real row was built. See docs/s2-teacher-volume.md.
"""

import math
import random
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction

from adapters.tanyao_features import COLUMNS_C3
from scripts import diagnose_monzen as dm
from scripts.compare_semantic import ordinal_bin

_COL = {name: j for j, name in enumerate(COLUMNS_C3)}
M1 = tuple(f"m1.k{k}" for k in range(1, 6))
M1H = tuple(f"m1h.k{k}" for k in range(1, 6))
MODELS = ("m0", *M1, *M1H, "m2", "m3", "m4")
OPPORTUNITIES = ("dora", "dora_tie", "tanyao", "yakuhai", "yakuhai_break")


@dataclass(frozen=True)
class Rule:
    """Investment margins and screening guards, not tests of superiority."""

    volume_margin: float = 0.02
    last_growth_margin: float = 0.01
    max_shanten_loss_increase: tuple[int, int] = (1, 100)
    max_dora_keep_decrease: tuple[int, int] = (2, 100)
    bootstrap_seed: str = "lisjong-learning-24-s2-bootstrap-v1"
    bootstrap_reps: int = 10_000
    # Linear dependence on TRAIN, on squared residuals of unit-variance columns.
    pivot_tolerance: float = 1e-9
    min_tanyao_residual: float = 1e-6


# -- linear dependence (TRAIN only) ---------------------------------------------------


def dependence(decisions, rule: Rule) -> dict:
    """Is the last column a linear function of the others, within decisions?

    Only differences between candidates of one decision reach a softmax, so each
    decision is centred first. Pivoted elimination of the pooled correlation matrix;
    `residual` is 1 - R^2 of the last column on all the others.
    """
    n = len(COLUMNS_C3) + 8
    gram = [[0.0] * n for _ in range(n)]
    for vectors in decisions:
        columns = list(zip(*vectors, strict=True))
        if len(columns) != n:
            raise ValueError("unexpected vector length")
        centred = []
        for c in columns:
            # From the first candidate, so that a constant column is exactly zero.
            c = [v - c[0] for v in c]
            mean = math.fsum(c) / len(c)
            centred.append([v - mean for v in c])
        for i, a in enumerate(centred):
            row = gram[i]
            for j in range(i, n):
                row[j] += sum(map(float.__mul__, a, centred[j]))
    scale = [math.sqrt(gram[i][i]) for i in range(n)]
    s = [
        [
            gram[min(i, j)][max(i, j)] / (scale[i] * scale[j])
            if scale[i] and scale[j]
            else 0.0
            for j in range(n)
        ]
        for i in range(n)
    ]
    last, left, rank = n - 1, set(range(n - 1)), 0
    while left:
        p = max(sorted(left), key=lambda i: s[i][i])
        if s[p][p] <= rule.pivot_tolerance:
            break
        left.discard(p)
        rank += 1
        pivot = list(s[p])
        for i in (*left, last):
            f = pivot[i] / pivot[p]
            for j in (*left, last):
                s[i][j] -= f * pivot[j]
    residual = max(s[last][last], 0.0)
    return {
        "columns": n,
        "rank_without_tanyao": rank,
        "rank": rank + (residual > rule.pivot_tolerance),
        "constant_columns": [i for i in range(n) if not scale[i]],
        "tanyao_residual": residual,
        "independent": residual >= rule.min_tanyao_residual,
    }


# -- behaviour of one choice --------------------------------------------------------


def dora_value(action: int, columns: tuple) -> int:
    """Dora plus red five given up by this discard. G has one indicator: at most 2."""
    return round(2 * columns[_COL["discard_dora"]]) + int(action // 2 >= 34)


@dataclass(frozen=True)
class Scene:
    """Model-independent sets of one SELECT row (the S1 definitions of Issue #24).

    M: minimum post-discard shanten; S: those of M with maximum visible ukeire. Each
    opportunity maps to the actions that take it; it exists only if that set does.
    `dora_tie`: S offers different dora values; taking = in S, giving up the least.
    """

    minimum: frozenset
    fastest: frozenset
    takes: dict

    @classmethod
    def of(cls, row) -> "Scene":
        cols = row.columns
        sg, ug = _COL["shanten_gap"], _COL["ukeire_gap"]
        pair, tanyao = _COL["yakuhai_pair_break"], _COL["tanyao_gap"]
        m = frozenset(a for a in row.legal if cols[a][sg] == 0)
        s = frozenset(a for a in m if cols[a][ug] == 0)
        value = {a: dora_value(a, cols[a]) for a in m}
        takes = {}

        def offer(name, better):
            if better:
                takes[name] = frozenset(better)

        offer("dora", {a for a in m - s if value[a] < min(value[b] for b in s)})
        low = min(cols[b][tanyao] for b in s)
        offer("tanyao", {a for a in m - s if cols[a][tanyao] < low})
        if all(cols[a][pair] == 1 for a in s):
            offer("yakuhai", {a for a in m - s if cols[a][pair] == 0})
        breaks = {a for a in m if cols[a][pair] == 1}
        if len(breaks) < len(m):
            offer("yakuhai_break", breaks)
        values = {value[a] for a in s}
        if len(values) > 1:
            offer("dora_tie", {a for a in s if value[a] == min(values)})
        return cls(m, s, takes)


def behaviour(scenes, choices) -> dict:
    out = {
        "rows": len(choices),
        "not_minimum_shanten": sum(
            c not in s.minimum for s, c in zip(scenes, choices, strict=True)
        ),
        "gave_up_ukeire": sum(
            c in s.minimum and c not in s.fastest for s, c in zip(scenes, choices)
        ),
        "opportunities": {},
    }
    for name in OPPORTUNITIES:
        having = [
            (s.takes[name], c) for s, c in zip(scenes, choices) if name in s.takes
        ]
        out["opportunities"][name] = {
            "rows": len(having),
            "taken": sum(c in takes for takes, c in having),
        }
    return out


# -- cross-entropy and the paired bootstrap ------------------------------------------


def _mean(values) -> float | None:
    values = list(values)
    return math.fsum(values) / len(values) if values else None


def _grouped(rows, key) -> dict:
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[key(r)].append(i)
    return {str(k): groups[k] for k in sorted(groups)}


def model_summary(rows, preds, operators: dict) -> dict:
    """`preds`: one dict per row with choice, loss and kind_loss."""

    def ce(idx):
        return {"rows": len(idx), "loss": _mean(preds[i]["loss"] for i in idx)}

    def same_kind(i):
        return dm._kind(preds[i]["choice"]) == dm._kind(rows[i].label)

    games = _grouped(rows, lambda r: r.game_id)
    return {
        **ce(range(len(rows))),
        "kind_loss": _mean(p["kind_loss"] for p in preds),
        "agreement": sum(p["choice"] == r.label for p, r in zip(preds, rows)),
        "kind_agreement": sum(map(same_kind, range(len(rows)))),
        "game_equal_loss": _mean(ce(idx)["loss"] for idx in games.values()),
        "by_teacher": {k: ce(v) for k, v in _grouped(rows, lambda r: r.bot).items()},
        "by_operator": {
            k: ce(v) for k, v in _grouped(rows, lambda r: operators[r.bot]).items()
        },
        "by_own_discard_ordinal": {
            k: ce(v)
            for k, v in _grouped(rows, lambda r: ordinal_bin(r.ordinal)).items()
        },
    }


# Differences of mean cross-entropy, named first minus second.
CONTRASTS = {
    "volume_m1_minus_m2": (M1, ("m2",)),
    "growth_m1_minus_m1h": (M1, M1H),
    "growth_m1h_minus_m2": (M1H, ("m2",)),
    "feature_m3_minus_m2": (("m3",), ("m2",)),
    "feature_old_teachers_m4_minus_m0": (("m4",), ("m0",)),
    "teacher_set_m0_minus_m1": (("m0",), M1),
    **{f"volume_{m}_minus_m2": ((m,), ("m2",)) for m in M1},
}


def _order(values: list, q: Fraction) -> float:
    """The q-quantile as an order statistic: of 10,000 values the 250th and 9,750th."""
    return sorted(values)[math.ceil(q * len(values)) - 1]


def _interval(values: list) -> list | None:
    if not values:
        return None
    return [_order(values, Fraction(25, 1000)), _order(values, Fraction(975, 1000))]


def compare(rows, games, preds: dict, scenes, rule: Rule) -> dict:
    """Point differences and 95% percentile intervals over whole SELECT games.

    Each replicate draws the games with replacement once for every model and quantity
    and recomputes row-weighted means. `games`: every valid SELECT game, also those
    without a G row. The interval covers the choice of SELECT games for fixed fits only.
    """
    where = _grouped(rows, lambda r: r.game_id)
    by_game = [where.get(g, []) for g in games]
    if sum(map(len, by_game)) != len(rows) or not rows:
        raise ValueError("SELECT rows and games differ")
    counts = [len(idx) for idx in by_game]
    loss = {
        m: [math.fsum(preds[m][i]["loss"] for i in idx) for idx in by_game]
        for m in MODELS
    }
    outside, kept = {}, {}
    for m in ("m2", "m3"):
        chosen = [p["choice"] for p in preds[m]]
        outside[m] = [
            sum(chosen[i] not in scenes[i].minimum for i in idx) for idx in by_game
        ]
        kept[m] = [
            sum(chosen[i] in scenes[i].takes.get("dora_tie", ()) for i in idx)
            for idx in by_game
        ]
    ties = [sum("dora_tie" in scenes[i].takes for i in idx) for idx in by_game]

    def evaluate(draw):
        n = sum(counts[g] for g in draw)
        if not n:
            return None
        mean = {m: math.fsum(v[g] for g in draw) / n for m, v in loss.items()}
        out = {
            name: math.fsum(mean[m] for m in a) / len(a)
            - math.fsum(mean[m] for m in b) / len(b)
            for name, (a, b) in CONTRASTS.items()
        }
        out["not_minimum_shanten_m3_minus_m2"] = (
            sum(outside["m3"][g] - outside["m2"][g] for g in draw) / n
        )
        having = sum(ties[g] for g in draw)
        out["dora_keep_m3_minus_m2"] = (
            sum(kept["m3"][g] - kept["m2"][g] for g in draw) / having
            if having
            else None
        )
        return out

    point = evaluate(range(len(games)))
    rng = random.Random(rule.bootstrap_seed)
    samples, undefined = defaultdict(list), dict.fromkeys(point, 0)
    for _ in range(rule.bootstrap_reps):
        got = evaluate(rng.choices(range(len(games)), k=len(games)))
        for name in point:
            value = None if got is None else got[name]
            if value is None:
                undefined[name] += 1
            else:
                samples[name].append(value)
    return {
        "games": len(games),
        "rows": len(rows),
        "dora_tie_rows": sum(ties),
        "guards": {
            "not_minimum_shanten": {m: sum(v) for m, v in outside.items()},
            "dora_kept": {m: sum(v) for m, v in kept.items()},
        },
        "differences": {
            name: {
                "estimate": point[name],
                "interval95": _interval(samples[name]),
                "undefined_replicates": undefined[name],
            }
            for name in point
        },
    }


def judge(comparison: dict, rule: Rule) -> dict:
    """The fixed reading of the one run. An undefined quantity never passes."""
    d, n = comparison["differences"], comparison["rows"]
    low, high = d["volume_m1_minus_m2"]["interval95"]
    volume = (
        "practical"
        if low >= rule.volume_margin
        else "low_priority"
        if high < rule.volume_margin
        else "unclear"
    )
    better = d["feature_m3_minus_m2"]["interval95"][1] < 0
    outside = comparison["guards"]["not_minimum_shanten"]
    kept, ties = comparison["guards"]["dora_kept"], comparison["dora_tie_rows"]
    num, den = rule.max_shanten_loss_increase
    shanten_ok = n > 0 and (outside["m3"] - outside["m2"]) * den <= num * n
    num, den = rule.max_dora_keep_decrease
    dora_ok = ties > 0 and (kept["m2"] - kept["m3"]) * den <= num * ties
    feature = better and shanten_ok and dora_ok
    growth = d["growth_m1h_minus_m2"]["estimate"]
    return {
        "volume": volume,
        "feature": {
            "cross_entropy_improved": better,
            "shanten_guard": shanten_ok,
            "dora_guard": dora_ok,
            "m3_is_a_candidate": feature,
        },
        "s3_candidates": ["m2", *(["m3"] if feature else [])],
        "more_training_games": {
            "volume_practical": volume == "practical",
            "last_growth_at_least_margin": growth >= rule.last_growth_margin,
            "intended_use": "decided by a person, not here",
        },
    }


def collisions(rows, vectors, preds: dict) -> dict:
    """Candidates sharing the teacher's vector under the C2 and C3 columns."""
    out = {}
    for name, width in (("m2", len(COLUMNS_C3) - 1), ("m3", len(COLUMNS_C3))):
        shared = unreachable = 0
        for r, local in zip(rows, vectors, strict=True):
            full = {a: x + r.columns[a][:width] for a, x in local.items()}
            same = [a for a, x in full.items() if x == full[r.label]]
            shared += len(same) > 1
            unreachable += min(same) < r.label
        out[name] = {
            "teacher_vector_shared": shared,
            "teacher_unreachable": unreachable,
            "argmax_tie": sum(p["tie"] for p in preds[name]),
        }
    return out


def analyse(rows, games, preds: dict, vectors, operators: dict, rule: Rule) -> dict:
    """Everything reported about SELECT; `verify` recomputes exactly this."""
    scenes = [Scene.of(r) for r in rows]
    comparison = compare(rows, games, preds, scenes, rule)
    choices = {m: [p["choice"] for p in preds[m]] for m in MODELS}
    per_order = {
        name: [_mean(p["loss"] for p in preds[m]) for m in group]
        for name, group in (("m1", M1), ("m1h", M1H))
    }
    return {
        "uniform_loss": _mean(math.log(len(r.legal)) for r in rows),
        "models": {m: model_summary(rows, preds[m], operators) for m in MODELS},
        "subset_spread": {
            name: {"mean": _mean(v), "min": min(v), "max": max(v)}
            for name, v in per_order.items()
        },
        "behaviour": {
            "teacher": behaviour(scenes, [r.label for r in rows]),
            **{m: behaviour(scenes, choices[m]) for m in MODELS},
        },
        "collisions": collisions(rows, vectors, preds),
        "comparison": comparison,
        "judgment": judge(comparison, rule),
    }
