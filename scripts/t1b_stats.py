"""T1 stage B: every number of SELECT, from the saved decisions alone. Stdlib only.

One decision is a dict: `table`, `head`, `ids` (ascending action numbers), `same` (one
key per candidate, equal for the same move drawn or held), `families`, `target`,
`teacher` and `parent` (action numbers), `scores` (by model), and for a possible riichi
`riichi_tile`, `parent_tile` and `left_out` ("all" or "part" of the declaration tiles that
the teacher did not list because their waits are used up, or None). See
docs/t1b-teacher-b.md.
"""

import math
import random
from collections import Counter, defaultdict

from scripts import t1b_plan as tp

MIN_CE = 0.02
MIN_POINTS = 2.0
GO, NO_GO, OPEN, NONE = "GO", "NO-GO", "INCONCLUSIVE", "判定不能"


def cross_entropy(scores, target) -> float:
    """Natural logarithm, over the legal candidates of one decision."""
    top = max(scores)
    total = math.fsum(math.exp(s - top) for s in scores)
    norm = top + math.log(total)
    return math.fsum(p * (norm - s) for s, p in zip(scores, target, strict=True) if p)


def choice(ids, scores) -> int:
    """The highest score; the smallest action number of an exact tie."""
    return min(zip(ids, scores, strict=True), key=lambda x: (-x[1], x[0]))[0]


def _agrees(decision: dict, action: int) -> bool:
    same = dict(zip(decision["ids"], decision["same"], strict=True))
    return same[action] == same[decision["teacher"]]


def table_sums(decisions: list[dict], plan) -> dict[str, dict]:
    """Per table: the number of decisions, and sums that a resample only adds up."""
    names = (*tp.model_names(plan), tp.LINEAR)
    out: dict[str, dict] = defaultdict(lambda: defaultdict(list))
    for d in decisions:
        if d["ids"] != sorted(set(d["ids"])) or set(d["scores"]) != set(names):
            raise ValueError("not a scored decision")
        sums = out[d["table"]]
        sums["n"].append(1)
        for name in names:
            sums[f"ce {name}"].append(cross_entropy(d["scores"][name], d["target"]))
        for width in plan.widths:
            name = tp.model_name(plan.tables, width, 0)
            chosen = choice(d["ids"], d["scores"][name])
            sums[f"agree {name}"].append(_agrees(d, chosen))
        sums["agree parent"].append(_agrees(d, d["parent"]))
    return {t: {k: math.fsum(v) for k, v in s.items()} for t, s in out.items()}


def questions(total: dict, width: int, plan) -> dict[str, float]:
    """The differences of one sample. A positive one speaks for the first-named side."""
    n = total["n"]

    def ce(tables, width):
        names = [tp.model_name(tables, width, init) for init in tp.INITS]
        return math.fsum(total[f"ce {name}"] / n for name in names) / len(names)

    small, large = plan.widths
    full, half = plan.tables, plan.half_tables
    init0 = tp.model_name(full, width, 0)
    return {
        "1 linear - network": total[f"ce {tp.LINEAR}"] / n - ce(full, width),
        **{
            f"2a half - full, width {w}": ce(half, w) - ce(full, w) for w in plan.widths
        },
        **{
            f"2b {small} - {large}, {t} tables": ce(t, small) - ce(t, large)
            for t in (full, half)
        },
        "3 init-0 - parent, points": 100
        * (total[f"agree {init0}"] - total["agree parent"])
        / n,
    }


def verdict(low: float, high: float, least: float) -> str:
    if high < least:
        return NO_GO
    return GO if low > 0 else OPEN


def judge(decisions: list[dict], tables: list[str], width: int, plan) -> dict:
    """One head. The tables are resampled whole, in the order of their names."""
    sums = table_sums(decisions, plan)
    if not set(sums) <= set(tables):
        raise ValueError("a decision of another table")
    known = {"decisions": len(decisions), "tables_with_decisions": len(sums)}
    order = sorted(tables)
    keys = sorted({k for s in sums.values() for k in s})
    rows = [[sums.get(t, {}).get(k, 0.0) for k in keys] for t in order]

    def pooled(indices):
        return dict(
            zip(
                keys,
                map(sum, zip(*(rows[i] for i in indices), strict=True)),
                strict=True,
            )
        )

    rng = random.Random(tp.BOOTSTRAP_SEED)
    draws = [
        [rng.randrange(len(order)) for _ in order] for _ in range(plan.bootstrap_reps)
    ]
    if not decisions or any(all(order[i] not in sums for i in d) for d in draws):
        return known | {"verdict": NONE, "questions": {}, "enters_stage_c": False}
    point = questions(pooled(range(len(order))), width, plan)
    samples = [questions(pooled(d), width, plan) for d in draws]
    rank = plan.bootstrap_reps // 40  # the 250th and the 9,750th of 10,000
    out = {}
    for name, value in point.items():
        values = sorted(s[name] for s in samples)
        low, high = values[rank - 1], values[-rank - 1]
        least = MIN_POINTS if name.startswith("3") else MIN_CE
        out[name] = {
            "difference": value,
            "interval": [low, high],
            "least": least,
            "verdict": verdict(low, high, least),
        }
    go = out["3 init-0 - parent, points"]["verdict"] == GO
    return known | {"width": width, "questions": out, "enters_stage_c": go}


def _rate(part: int, whole: int) -> float | None:
    return part / whole if whole else None


def reports(decisions: list[dict], width: int, plan) -> dict:
    """Counts that change no verdict."""
    name = tp.model_name(plan.tables, width, 0)
    better, worse, acting = Counter(), Counter(), Counter()
    top_differs, tied, gain, source_only, tiles, tiles_differ = 0, 0, 0, 0, 0, 0
    left = {kind: Counter() for kind in ("all", "part")}
    left_tables = {kind: set() for kind in left}
    for d in decisions:
        mine = choice(d["ids"], d["scores"][name])
        family = dict(zip(d["ids"], d["families"], strict=True))
        ours, parents = _agrees(d, mine), _agrees(d, d["parent"])
        better[family[d["teacher"]]] += ours and not parents
        worse[family[d["teacher"]]] += parents and not ours
        if family[d["teacher"]] != "pass":
            acting.update(n=1, network=ours, parent=parents)
        share = dict(zip(d["ids"], d["target"], strict=True))[d["teacher"]]
        if max(d["target"]) > share:  # only the sum of the riichi tiles can do this
            top_differs += 1
            gain += ours - parents
        else:  # as large as another one, with the larger action number
            tied += choice(d["ids"], d["target"]) != d["teacher"]
        source_only += ours and mine != d["teacher"]
        if (kind := d.get("left_out")) is not None:
            left[kind].update(n=1, network=ours, parent=parents)
            left_tables[kind].add(d["table"])
        if d.get("riichi_choices", 0) > 1:
            tiles += 1
            tiles_differ += d["riichi_tile"] != d["parent_tile"]
    n = len(decisions)
    return {
        "better_by_action": dict(sorted(better.items())),
        "worse_by_action": dict(sorted(worse.items())),
        "not_pass": {
            "decisions": acting["n"],
            "network": _rate(acting["network"], acting["n"]),
            "parent": _rate(acting["parent"], acting["n"]),
        },
        "reply_is_not_the_largest_target": {
            "decisions": top_differs,
            "equal_shares_apart": tied,
            "agreement_gained": gain,
            "points_of_the_whole": None if not n else 100 * gain / n,
            "largest_possible_points": None if not n else 100 * top_differs / n,
        },
        "riichi_left_out": {
            kind: {
                "decisions": found["n"],
                "tables": len(left_tables[kind]),
                "network_agrees": found["network"],
                "parent_agrees": found["parent"],
                "points_of_the_whole": None
                if not n
                else 100 * (found["network"] - found["parent"]) / n,
            }
            for kind, found in left.items()
        },
        "same_tile_other_source": source_only,
        "riichi_with_several_tiles": {"decisions": tiles, "other_tile": tiles_differ},
    }


def result(decisions: list[dict], tables: list[str], widths: dict, plan) -> dict:
    """`widths` maps each trained head to its frozen width."""
    out = {}
    for head, width in widths.items():
        mine = [d for d in decisions if d["head"] == head]
        out[head] = {
            **judge(mine, tables, width, plan),
            "reports": reports(mine, width, plan),
        }
    return out
