"""Issue #12 stage A: structural-shanten diagnosis of the saved discard-v1 TRAIN rows.

Reads only `run.json`, `manifest.json`, `train.rows` and `model.txt` of the completed
initial run (#1). `validation.rows` is never opened. Each row's label stays on the host:
the real v1 worker scores the label-free `D1` request, then the host compares the
teacher's and v1's choices inside the same legal set.

Shanten reuses lisjong `structural_efficiency` (pinned revision of the Arena venv):
`post_discard_concealed_hand` removes the actual discard identity and a decision-local
`StructuralShantenEvaluator` calls the public `calculate_shanten` (standard, seven pairs
and thirteen orphans with no call; standard only after calls). Rows carry no meld,
river or dora information: the call count follows from the concealed-hand size.

Fixed identities, limits and the continuation rule are below; changing any of them is
a new diagnosis plan. Linux only (`resource`). See docs/shanten-diagnosis.md.
"""

import argparse
import json
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

import _lisjong_native
from lisjong import (
    action_vocabulary,
    hand_evaluation,
    policy_contract,
    structural_efficiency,
)
from lisjong.policy_contract import Tile, TileCategory, TileType
from lisjong.structural_efficiency import (
    StructuralShantenEvaluator,
    post_discard_concealed_hand,
)

from adapters.discard_policy import _tile, parse_scores
from adapters.games import split_order
from adapters.run import (
    PLAN,
    RUN_SCHEMA,
    Plan,
    Stop,
    _check_output,
    _create,
    _file_digest,
    _json_digest,
    _Meter,
    _provenance,
    _strict,
    _tree_digest,
    evaluate,
    load_manifest,
    split_row,
)
from adapters.worker import ScoreProcess, WorkerError

SCHEMA = "lisjong-learning-shanten-diagnosis-v1"
INPUTS = ("manifest.json", "train.rows", "model.txt")


@dataclass(frozen=True)
class Expected:
    """Identities fixed before the data is read. Values from #1's recorded run."""

    run_json: str = "1d33ea308351590a2f6b4cb86860eb5f68e043625ed137edbd021bc80c01e48f"
    manifest: str = "5a2fa66f001c8c35b033b16ae0358693ffe110b5d0c8f1fef6e3fe690b50be2d"
    train_rows: str = "aede8b847346532eac3d40daac3cdfd83cd2f2180108d18db01615c55bbe238a"
    model: str = "a36e020a9eb7edf1fd5f1bdfd7bc29f08cbce7807ab9bd4bb5504e4514db5138"
    worker: str = "75ba59b5551ff89c1a78651a4f002dedf0b3d0c9a2598b73db2ebae6750747f9"
    plan: str = "820a7490995ff798bc9cac6f81c29f38486ea496a8c69f7bdca6dcffae9a037a"
    # lisjong c0bf758: structural_efficiency.py and the hand_evaluation *.py tree
    structural_efficiency: str = (
        "a331c83cb571c3beaf3595e4d0f5422a5249a093aa1a8f891789c1e08098591c"
    )
    hand_evaluation_tree: str = (
        "23bb5068543c6234f35277e304964b3e30f19b68cf93bc4da2c651dac685d7df"
    )
    native_api_version: int = 3
    train_games: int = 8
    train_rows_count: int = 3536


@dataclass(frozen=True)
class Limits:
    """Field names match `adapters.run._Meter`."""

    max_run_seconds: float = 600
    max_host_rss_bytes: int = 2 << 30
    score_timeout_seconds: float = 5
    max_output_bytes: int = 1 << 20


@dataclass(frozen=True)
class Rule:
    """Pre-registered continuation rule. It recommends; B and C need separate approval."""

    # B (shanten difference): v1 misses a minimum-shanten discard the teacher took...
    min_teacher_only_min_share: float = 0.05
    # ...the net gap in minimum-shanten rate is material...
    min_net_min_rate_gap: float = 0.03
    # ...and the direction holds in most TRAIN games (strictly higher teacher rate).
    min_games_same_direction: int = 6
    # Room within minimum shanten: both chose minimum shanten, different base tile type.
    min_same_shanten_room_share: float = 0.10


@dataclass(frozen=True)
class Config:
    expected: Expected = field(default_factory=Expected)
    limits: Limits = field(default_factory=Limits)
    rule: Rule = field(default_factory=Rule)

    def digest(self) -> str:
        return _json_digest(asdict(self))


CONFIG = Config()


def _all_tiles() -> dict[int, Tile]:
    ranks = ((TileCategory.MANZU, 9), (TileCategory.PINZU, 9), (TileCategory.SOUZU, 9))
    tiles = [Tile(TileType(c, r)) for c, n in ranks for r in range(1, n + 1)]
    tiles += [Tile(TileType(TileCategory.HONOR, r)) for r in range(1, 8)]
    tiles += [Tile(TileType(c, 5), is_red=True) for c, _ in ranks]
    # The inverse of the worker encoding itself, so the two cannot drift apart.
    by_id = {_tile(t): t for t in tiles}
    if sorted(by_id) != list(range(37)):
        raise AssertionError("tile encoding is not a bijection onto 0..36")
    return by_id


TILES = _all_tiles()
_HAND_SIZES = frozenset({2, 5, 8, 11, 14})  # a drawn tile with 4..0 calls


def _base(tile_id: int) -> int:
    """Base tile type 0..33: red fives fold into their suit's five."""
    return (4, 13, 22)[tile_id - 34] if tile_id >= 34 else tile_id


def _ints(raw: bytes) -> list[int]:
    if not raw.isascii() or any(not v.isdigit() for v in raw.split(b",")):
        raise ValueError("malformed request field")
    return [int(v) for v in raw.split(b",")]


def parse_request(request: bytes) -> tuple[int, tuple[int, ...], tuple[int, ...]]:
    """Drawn tile, concealed hand and legal action IDs of one label-free `D1` request.

    Fails closed on anything the worker contract or the discard identity forbids.
    """
    fields = request.split()
    if not request.endswith(b"\n") or len(fields) != 4 or fields[0] != b"D1":
        raise ValueError("not a D1 request")
    (drawn,), hand, legal = (_ints(f) for f in fields[1:])
    if (
        any(t not in TILES for t in (drawn, *hand))
        or len(hand) not in _HAND_SIZES
        or drawn not in hand
        or max(Counter(map(_base, hand)).values()) > 4
    ):
        raise ValueError("invalid concealed hand")
    if len(legal) < 2 or legal != sorted(set(legal)):
        raise ValueError("legal actions must be at least two, ascending and unique")
    for action in legal:
        tile, tsumogiri = divmod(action, 2)
        if tile not in hand or (tsumogiri and tile != drawn):
            raise ValueError("legal action outside the concealed hand")
    return drawn, tuple(hand), tuple(legal)


def post_discard_shanten(hand: tuple[int, ...], legal: tuple[int, ...]) -> dict:
    """s(a) for each legal action: one decision-local evaluator, actual discard identity."""
    tiles = tuple(TILES[t] for t in hand)
    evaluator = StructuralShantenEvaluator()
    return {
        a: evaluator.calculate(post_discard_concealed_hand(tiles, TILES[a // 2]))
        for a in legal
    }


def _relation(teacher: int, chosen: int) -> str:
    if teacher == chosen:
        return "same_action"
    if teacher // 2 == chosen // 2:
        return "tsumogiri_only"  # same tile identity, hand vs tsumogiri differs
    if _base(teacher // 2) == _base(chosen // 2):
        return "red_only"  # same base tile type, red vs ordinary five
    return "different_type"


@dataclass(frozen=True)
class RowFacts:
    min_shanten: int
    teacher_delta: int
    v1_delta: int
    min_actions: int
    min_types: int  # distinct base tile types among minimum-shanten actions
    relation: str
    same_tile_both_flags: bool  # a tile identity can be discarded from hand or drawn
    red_and_ordinary: bool  # a red five and an ordinary five of one suit are legal


def diagnose_row(teacher: int, request: bytes, chosen: int) -> RowFacts:
    _, hand, legal = parse_request(request)
    if teacher not in legal or chosen not in legal:
        raise ValueError("teacher or v1 choice outside the legal set")
    s = post_discard_shanten(hand, legal)
    low = min(s.values())
    minimum = [a for a in legal if s[a] == low]
    identities = Counter(a // 2 for a in legal)
    bases = {}
    for tile in identities:
        bases.setdefault(_base(tile), set()).add(tile)
    return RowFacts(
        min_shanten=low,
        teacher_delta=s[teacher] - low,
        v1_delta=s[chosen] - low,
        min_actions=len(minimum),
        min_types=len({_base(a // 2) for a in minimum}),
        relation=_relation(teacher, chosen),
        same_tile_both_flags=max(identities.values()) > 1,
        red_and_ordinary=any(len(v) > 1 for v in bases.values()),
    )


class Tally:
    """Counts with their denominators. Rates are derived only in `document()`."""

    def __init__(self):
        self.rows = 0
        self.c = Counter()
        self.hist = {k: Counter() for k in ("teacher_delta", "v1_delta")}
        self.hist |= {k: Counter() for k in ("min_actions", "min_types")}
        self.by_min = {}

    def add(self, f: RowFacts) -> None:
        self.rows += 1
        t, v = f.teacher_delta == 0, f.v1_delta == 0
        self.c["teacher_min"] += t
        self.c["v1_min"] += v
        self.c["teacher_delta_sum"] += f.teacher_delta
        self.c["v1_delta_sum"] += f.v1_delta
        cell = ("neither_min", "v1_only_min", "teacher_only_min", "both_min")[2 * t + v]
        self.c[cell] += 1
        self.c[f.relation] += 1
        self.c["both_min_different_type"] += t and v and f.relation == "different_type"
        self.c["multiple_min_types"] += f.min_types > 1
        self.c["same_tile_both_flags"] += f.same_tile_both_flags
        self.c["red_and_ordinary"] += f.red_and_ordinary
        for key in self.hist:
            self.hist[key][getattr(f, key)] += 1
        level = self.by_min.setdefault(f.min_shanten, Counter())
        level.update(rows=1, teacher_min=t, v1_min=v)

    def document(self) -> dict:
        keys = (
            "teacher_min v1_min teacher_delta_sum v1_delta_sum both_min "
            "teacher_only_min v1_only_min neither_min same_action tsumogiri_only "
            "red_only different_type both_min_different_type multiple_min_types "
            "same_tile_both_flags red_and_ordinary"
        ).split()
        n = self.rows
        return {
            "rows": n,
            "counts": {k: self.c[k] for k in keys},
            "rates": {
                "teacher_min": self.c["teacher_min"] / n,
                "v1_min": self.c["v1_min"] / n,
                "teacher_mean_delta": self.c["teacher_delta_sum"] / n,
                "v1_mean_delta": self.c["v1_delta_sum"] / n,
                "imitation_agreement": self.c["same_action"] / n,
            }
            if n
            else None,
            "histograms": {
                k: {str(x): h[x] for x in sorted(h)} for k, h in self.hist.items()
            },
            "by_min_shanten": {
                str(m): dict(sorted(self.by_min[m].items()))
                for m in sorted(self.by_min)
            },
        }


def judge(overall: dict, games: list[dict], rule: Rule) -> dict:
    """Apply the pre-registered rule to the counts. A recommendation, not an approval."""
    n, c = overall["rows"], overall["counts"]
    teacher_only = c["teacher_only_min"] / n
    gap = (c["teacher_min"] - c["v1_min"]) / n
    same_direction = sum(
        g["counts"]["teacher_min"] > g["counts"]["v1_min"] for g in games
    )
    room = c["both_min_different_type"] / n
    b = (
        teacher_only >= rule.min_teacher_only_min_share
        and gap >= rule.min_net_min_rate_gap
        and same_direction >= rule.min_games_same_direction
    )
    same_shanten = room >= rule.min_same_shanten_room_share
    if b:
        recommendation = "propose_stage_b"
    elif same_shanten:
        recommendation = "hold_stage_b_same_shanten_candidate"
    else:
        recommendation = "hold_stage_b_defense_or_other_candidate"
    return {
        "teacher_only_min_share": teacher_only,
        "net_min_rate_gap": gap,
        "games_teacher_min_rate_higher": same_direction,
        "games": len(games),
        "same_shanten_room_share": room,
        "stage_b_criteria_met": b,
        "same_shanten_room_met": same_shanten,
        "recommendation": recommendation,
    }


def _sha(path: Path, expected: str, what: str) -> None:
    if _file_digest(path) != expected:
        raise Stop(f"{what} differs from the fixed identity")


def _check_inputs(run_dir: Path, worker, config: Config) -> dict:
    """Identity and game-boundary checks before any row is read. Fail closed."""
    exp = config.expected
    fixed = config == CONFIG
    _sha(run_dir / "run.json", exp.run_json, "run.json")
    record = json.loads((run_dir / "run.json").read_bytes(), object_pairs_hook=_strict)
    kind = record.get("data_kind")
    if record.get("schema") != RUN_SCHEMA or record.get("status") != "completed":
        raise Stop("not a completed discard-v1 run record")
    if fixed != (kind == "riichilab") or kind not in ("riichilab", "synthetic"):
        raise Stop("real data only with the fixed config; synthetic only for tests")
    plan = Plan(**record["plan"]["fields"])
    if not (plan.digest() == record["plan"]["sha256"] == exp.plan):
        raise Stop("plan digest differs")
    if fixed and plan != PLAN:
        raise Stop("plan differs from the fixed initial plan")
    for name, want in zip(INPUTS, (exp.manifest, exp.train_rows, exp.model)):
        _sha(run_dir / name, want, name)
        if record["files"][name]["sha256"] != want:
            raise Stop(f"{name} differs from run.json")
    if not (_file_digest(worker[0]) == record["code"]["worker_sha256"] == exp.worker):
        raise Stop("worker binary differs from the recorded one")
    for module, key in (
        (policy_contract, "lisjong_policy_contract_tree"),
        (action_vocabulary, "lisjong_action_vocabulary_tree"),
    ):
        if _tree_digest(module) != record["code"][key]:
            raise Stop(f"{key} differs from the recorded run")
    if _file_digest(structural_efficiency.__file__) != exp.structural_efficiency:
        raise Stop("lisjong structural_efficiency differs from the pinned revision")
    if _tree_digest(hand_evaluation) != exp.hand_evaluation_tree:
        raise Stop("lisjong hand_evaluation differs from the pinned revision")
    if _lisjong_native.API_VERSION != exp.native_api_version:
        raise Stop("native API version differs")

    # Game boundaries: run.json order and counts, cross-checked against the manifest
    # split. Rows carry no game ID; this correspondence is what `prepare_games` wrote.
    loaded_kind, games = load_manifest((run_dir / "manifest.json").read_bytes(), plan)
    order = [
        (g.game_id, "validation" if i < plan.validation_games else "train")
        for i, g in enumerate(split_order(games))
    ]
    entries = record["games"]
    if loaded_kind != kind or order != [(g["game_id"], g["split"]) for g in entries]:
        raise Stop("game split differs from the manifest")
    train = [g for g in entries if g["split"] == "train"]
    counts = [g["model_rows"] for g in train]
    if (
        len(train) != exp.train_games
        or any(type(n) is not int or n <= 0 for n in counts)
        or sum(counts) != exp.train_rows_count
        or record["files"]["train.rows"]["bytes"]
        != (run_dir / "train.rows").stat().st_size
    ):
        raise Stop("TRAIN game boundaries do not match the saved rows")
    native = Path(_lisjong_native.__file__)
    return {
        "record": record,
        "plan": plan,
        "train_games": [
            (i, g["game_id"], g["model_rows"]) for i, g in enumerate(train)
        ],
        "identity": {
            "run_json_sha256": exp.run_json,
            "plan_sha256": exp.plan,
            **{
                f"{n}_sha256": w
                for n, w in zip(INPUTS, (exp.manifest, exp.train_rows, exp.model))
            },
            "worker_sha256": exp.worker,
            "structural_efficiency_sha256": exp.structural_efficiency,
            "hand_evaluation_tree_sha256": exp.hand_evaluation_tree,
            "native_api_version": _lisjong_native.API_VERSION,
            "native_source_revision": _lisjong_native.SOURCE_REVISION,
            "native_module_sha256": _file_digest(native),
            "run_code_commit": record["code"]["commit"],
            "replay": json.loads((run_dir / "manifest.json").read_bytes())["replay"],
        },
    }


UNVERIFIED = (
    "Game boundaries come from run.json order and model_rows, not from the rows.",
    "Rows have no river, calls, dora or scores: non-minimum choices may be deliberate"
    " defense or value play and are not counted as mistakes.",
    "Structural shanten only; no ukeire or visible-tile counts (stage C).",
    "Imitation of the teachers is not playing strength; TRAIN rows were used to fit v1.",
    "VALIDATION rows are not opened.",
)


def diagnose(run_dir: Path, out: Path, worker, config: Config = CONFIG) -> dict:
    """Run once into a new directory. Every stop is final; nothing is retried."""
    run_dir, out = Path(run_dir).resolve(), Path(out).resolve()
    _check_output(out)
    meter = _Meter(config.limits)
    with meter.stage("preflight"):
        code = _provenance(worker, require_clean=config == CONFIG)
        checked = _check_inputs(run_dir, worker, config)
    out.mkdir()
    result = {
        "schema": SCHEMA,
        "status": "interrupted",
        "stop_reason": None,
        "config": {"fields": asdict(config), "sha256": config.digest()},
        "code": code,
        "identity": checked["identity"],
        "unverified": list(UNVERIFIED),
    }
    try:
        rows = (run_dir / "train.rows").read_bytes().splitlines(keepends=True)
        if len(rows) != config.expected.train_rows_count:
            raise Stop("TRAIN row count differs")
        model = (run_dir / "model.txt").read_bytes()
        overall, tallies = Tally(), []
        with meter.stage("diagnose"):
            proc = ScoreProcess(worker, timeout=config.limits.score_timeout_seconds)
            with proc:
                proc.write(model)
                proc.flush()
                if proc.readline(16) != b"READY1\n":
                    raise WorkerError("worker did not accept the model")
                start = 0
                for _, _, n in checked["train_games"]:
                    tally = Tally()
                    for row in rows[start : start + n]:
                        meter.check()
                        label, request, legal = split_row(row)
                        if not request.startswith(b"D1 "):
                            raise ValueError("label must not reach the worker")
                        proc.write(request)
                        proc.flush()
                        chosen, _ = parse_scores(proc.readline(8192), legal)
                        facts = diagnose_row(label, request, chosen)
                        tally.add(facts)
                        overall.add(facts)
                    tallies.append(tally)
                    start += n
            meter.worker["diagnose"] = proc.usage
        with meter.stage("recheck_train_metrics"):
            meter.worker["recheck"] = {}
            metrics = evaluate(
                worker,
                model,
                {"train": rows},
                checked["plan"],
                meter.check,
                meter.worker["recheck"],
            )
        recorded = checked["record"]["metrics"]["train"]
        if metrics["train"] != recorded:
            raise Stop("rescored TRAIN metrics differ from the recorded run")
        if overall.c["same_action"] != round(recorded["accuracy"] * len(rows)):
            raise Stop("diagnosis choices disagree with the recorded accuracy")
        doc = overall.document()
        games = [
            {"index": i, "game_id": gid, **t.document()}
            for (i, gid, _), t in zip(checked["train_games"], tallies, strict=True)
        ]
        result.update(
            overall=doc,
            games=games,
            judgment=judge(doc, games, config.rule),
            train_metrics=metrics["train"],
        )
        result["status"] = "completed"
    except Exception as error:  # any failure stops the diagnosis
        result["status"] = "stopped"
        result["stop_reason"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        result["resources"] = meter.report(out)
        data = json.dumps(result, indent=2, sort_keys=True).encode()
        if len(data) > config.limits.max_output_bytes:
            result = {k: result[k] for k in ("schema", "config", "resources")}
            result |= {"status": "stopped", "stop_reason": "Stop: output too large"}
            data = json.dumps(result, indent=2, sort_keys=True).encode()
        _create(out / "result.json", data)
    if result["status"] != "completed":  # e.g. the output limit: still a stop
        raise Stop(result["stop_reason"])
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -B -m scripts.diagnose_shanten")
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--worker", type=Path, required=True)
    args = parser.parse_args(argv)
    started = time.monotonic()
    result = diagnose(args.run_dir, args.out, (str(args.worker.resolve()),))
    print(
        json.dumps(
            {
                "status": result["status"],
                "config_sha256": result["config"]["sha256"],
                "judgment": result["judgment"],
                "overall": result["overall"],
                "wall_seconds": time.monotonic() - started,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
