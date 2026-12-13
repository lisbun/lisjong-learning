"""Issue #12 stage C: visible ukeire within minimum shanten on the saved TRAIN games.

Reconstructs only the eight TRAIN games of the initial run (#1) from their saved raw
logs through the same path that made the rows: `initial10.events_for`, Arena
`materialize_game` and `adapters.games._collect`. Each captured `DecisionContext` is
paired with its teacher row by observation ordinal and used only after the whole game
succeeded and its rows match `train.rows` byte for byte. VALIDATION games, their raw
logs, metadata and `validation.rows` are never opened. Contexts stay in memory.

Visible ukeire reuses lisjong `structural_efficiency` (`evaluate_post_discard_hands`,
`known_tile_counts`, `ukeire_count`); the riichi river check reuses
`belief.riichi_safe_tiles`. Stage A is recomputed and must match its saved result.
Identities, limits and the rule below were fixed before any reconstruction. See
docs/ukeire-diagnosis.md. Linux only (`resource`).
"""

import argparse
import importlib
import json
import shutil
import subprocess
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from importlib.metadata import version
from pathlib import Path

import _lisjong_native
from lisjong.belief import riichi_safe_tiles
from lisjong.belief.riichi_safe_tiles import derive_riichi_safe_tiles
from lisjong.structural_efficiency import (
    StructuralShantenEvaluator,
    evaluate_post_discard_hands,
    known_tile_counts,
    ukeire_count,
)

from adapters.discard_policy import _action, parse_scores, training_row
from adapters.games import _collect
from adapters.run import (
    PLAN,
    Stop,
    _check_output,
    _create,
    _file_digest,
    _json_digest,
    _Meter,
    _provenance,
    _strict,
    load_manifest,
    require_content,
    split_row,
)
from adapters.worker import ScoreProcess, WorkerError
from scripts import diagnose_shanten as stage_a
from scripts.initial10 import events_for

SCHEMA = "lisjong-learning-ukeire-diagnosis-v1"


@dataclass(frozen=True)
class Expected:
    """Identities beyond stage A's, fixed before reconstruction (#12 stage A records)."""

    stage_a_result: str = (
        "c0fc2d7324c70b9d9bb4a6a65273b8422d49c815fea5d2ef03cdb765167b98cd"
    )
    arena_revision: str = "265ce0576af423e9a9c8a3cd555a006b9cc10488"
    riichienv: str = "0.4.12"
    native_source_revision: str = "c0bf758d30696296839d67bad9ad4b95b4385651"
    # The extension module itself (`_lisjong_native._lisjong_native`), not __init__.py.
    native_extension: str = (
        "085f0b5cda10cac539ec98141b620e8d640e9e91dd4fb0a302e55f86bf731477"
    )
    riichi_safe_tiles: str = (
        "17861c62b519733c92328cefaa5982dc071926376152cfac498166a5cbde9af4"
    )


@dataclass(frozen=True)
class Limits:
    """Field names match `adapters.run._Meter`."""

    max_run_seconds: float = 900
    max_host_rss_bytes: int = 2 << 30
    score_timeout_seconds: float = 5
    max_output_bytes: int = 1 << 20
    min_free_disk_bytes: int = 1 << 30


@dataclass(frozen=True)
class Rule:
    """Pre-registered rule as exact fractions (numerator, denominator). Recommends only."""

    # C1: rows in D3 where the teacher's and v1's ukeire differ, share of all rows.
    room_share: tuple[int, int] = (8, 100)
    # C2a: D2 maximum-ukeire rate, teacher minus v1.
    max_rate_gap: tuple[int, int] = (5, 100)
    # C2b: among D3 rows with differing ukeire, share where the teacher's is larger.
    teacher_more_share: tuple[int, int] = (60, 100)
    # C3: TRAIN games where the teacher's D2 maximum-ukeire count is strictly larger.
    min_games: int = 6
    # Caution only (not a gate): riichi-facing share and teacher genbutsu in conflicts.
    caution_riichi_share: tuple[int, int] = (5, 100)
    caution_conflict_genbutsu: tuple[int, int] = (50, 100)


@dataclass(frozen=True)
class Config:
    stage_a: stage_a.Config = field(default_factory=lambda: stage_a.CONFIG)
    expected: Expected = field(default_factory=Expected)
    limits: Limits = field(default_factory=Limits)
    rule: Rule = field(default_factory=Rule)

    def digest(self) -> str:
        return _json_digest(asdict(self))


CONFIG = Config()


def _at_least(num: int, den: int, fraction: tuple[int, int]) -> bool:
    """num / den >= fraction, exactly. A zero denominator never meets a criterion."""
    return den > 0 and num * fraction[1] >= fraction[0] * den


def _ratio(num: int, den: int) -> float | None:
    return num / den if den else None


@dataclass(frozen=True)
class UkeireFacts:
    distinguishable: bool  # visible ukeire differs among minimum-shanten actions
    max_types: int  # base tile types reaching the maximum ukeire
    u_star: int
    teacher_u: int | None  # None when the action is not minimum shanten
    v1_u: int | None
    riichi: bool  # another player has declared riichi
    genbutsu_legal: bool  # a legal discard is in every riichi player's river
    teacher_genbutsu: bool
    v1_genbutsu: bool
    conflict: bool  # genbutsu legal, but no maximum-ukeire action is genbutsu
    teacher_conflict_choice: str | None  # genbutsu / max_ukeire / other
    v1_conflict_choice: str | None


def ukeire_facts(d, teacher: int, chosen: int, row_shanten: dict) -> UkeireFacts:
    """Visible ukeire of the minimum-shanten actions of one reconstructed decision."""
    evaluator = StructuralShantenEvaluator()
    evaluations = evaluate_post_discard_hands(d.input, d.legal_actions, evaluator)
    shanten = {_action(e.action): e.post_discard_shanten for e in evaluations}
    if shanten != row_shanten:
        raise Stop("context shanten differs from the saved row")
    low = min(shanten.values())
    known = known_tile_counts(d.input)  # before the discard; own hand included
    u = {
        _action(e.action): ukeire_count(e.post_discard_hand, known, low, evaluator)
        for e in evaluations
        if e.post_discard_shanten == low
    }
    star = max(u.values())
    by_type = {}
    for a, value in u.items():
        if by_type.setdefault(stage_a._base(a // 2), value) != value:
            raise Stop("one base tile type has two ukeire values")
    actions = {_action(a): a for a in d.legal_actions}
    riichi = derive_riichi_safe_tiles(d.input).by_riichi_player
    river = (
        frozenset.intersection(*(p.river_tile_types for p in riichi))
        if riichi
        else frozenset()
    )

    def genbutsu(a: int) -> bool:
        return actions[a].tile.tile_type in river

    conflict = any(map(genbutsu, actions)) and not any(
        genbutsu(a) for a, value in u.items() if value == star
    )

    def choice(a: int) -> str | None:
        if not conflict:
            return None
        if genbutsu(a):
            return "genbutsu"
        return "max_ukeire" if u.get(a) == star else "other"

    return UkeireFacts(
        distinguishable=len(set(by_type.values())) > 1,
        max_types=sum(v == star for v in by_type.values()),
        u_star=star,
        teacher_u=u.get(teacher),
        v1_u=u.get(chosen),
        riichi=bool(riichi),
        genbutsu_legal=any(map(genbutsu, actions)),
        teacher_genbutsu=genbutsu(teacher),
        v1_genbutsu=genbutsu(chosen),
        conflict=conflict,
        teacher_conflict_choice=choice(teacher),
        v1_conflict_choice=choice(chosen),
    )


_GAP_BINS = ((0, "0"), (2, "1-2"), (4, "3-4"), (8, "5-8"))


def _gap_bin(gap: int) -> str:
    return next((name for top, name in _GAP_BINS if gap <= top), "9+")


COUNT_KEYS = (
    "rows d1_rows d1_distinguishable d1_unique_max d2_rows d2_teacher_max d2_v1_max "
    "d2_both_max d2_teacher_only_max d2_v1_only_max d2_neither_max "
    "d2_teacher_gap_sum d2_v1_gap_sum d3_rows d3_teacher_more d3_v1_more d3_equal "
    "d3_teacher_minus_v1_sum excluded_teacher_only_min excluded_v1_only_min "
    "excluded_neither_min r_rows r_genbutsu_legal r_teacher_genbutsu r_v1_genbutsu "
    "r_conflict"
).split()


class UkeireTally:
    """Counts with explicit denominators: N, D1, D2, D3 and R (docs/ukeire-diagnosis.md)."""

    def __init__(self):
        self.c = Counter()
        self.hist = {k: Counter() for k in ("d1_max_types", "d2_teacher_gap")}
        self.hist["d2_v1_gap"] = Counter()
        self.conflict = {k: Counter() for k in ("teacher", "v1")}
        self.strata = {k: Counter() for k in ("0-1", "2+")}  # exploratory only

    def add(self, a: stage_a.RowFacts, f: UkeireFacts) -> None:
        c = self.c
        c["rows"] += 1
        if a.min_types > 1:
            c["d1_rows"] += 1
            c["d1_distinguishable"] += f.distinguishable
            c["d1_unique_max"] += f.max_types == 1
            self.hist["d1_max_types"][f.max_types] += 1
        t, v = a.teacher_delta == 0, a.v1_delta == 0
        if (f.teacher_u is not None) != t or (f.v1_u is not None) != v:
            raise Stop("minimum-shanten membership differs from stage A")
        if t and v:
            tm, vm = f.teacher_u == f.u_star, f.v1_u == f.u_star
            c["d2_rows"] += 1
            c["d2_teacher_max"] += tm
            c["d2_v1_max"] += vm
            cells = ("d2_neither_max", "d2_v1_only_max", "d2_teacher_only_max")
            c[(*cells, "d2_both_max")[2 * tm + vm]] += 1
            c["d2_teacher_gap_sum"] += f.u_star - f.teacher_u
            c["d2_v1_gap_sum"] += f.u_star - f.v1_u
            self.hist["d2_teacher_gap"][_gap_bin(f.u_star - f.teacher_u)] += 1
            self.hist["d2_v1_gap"][_gap_bin(f.u_star - f.v1_u)] += 1
            stratum = self.strata["0-1" if a.min_shanten <= 1 else "2+"]
            stratum.update(rows=1, teacher_max=tm, v1_max=vm)
            if a.relation == "different_type":
                c["d3_rows"] += 1
                diff = f.teacher_u - f.v1_u
                c[
                    "d3_teacher_more"
                    if diff > 0
                    else "d3_v1_more"
                    if diff
                    else "d3_equal"
                ] += 1
                c["d3_teacher_minus_v1_sum"] += diff
        else:
            c[
                (
                    "excluded_neither_min",
                    "excluded_v1_only_min",
                    "excluded_teacher_only_min",
                )[2 * t + v]
            ] += 1
        if f.riichi:
            c["r_rows"] += 1
            c["r_genbutsu_legal"] += f.genbutsu_legal
            c["r_teacher_genbutsu"] += f.teacher_genbutsu
            c["r_v1_genbutsu"] += f.v1_genbutsu
            c["r_conflict"] += f.conflict
            if f.conflict:
                self.conflict["teacher"][f.teacher_conflict_choice] += 1
                self.conflict["v1"][f.v1_conflict_choice] += 1

    def document(self) -> dict:
        c = self.c
        unequal = c["d3_teacher_more"] + c["d3_v1_more"]
        return {
            "counts": {k: c[k] for k in COUNT_KEYS},
            "rates": {  # null where the denominator is zero
                "d1_distinguishable": _ratio(c["d1_distinguishable"], c["d1_rows"]),
                "d2_teacher_max": _ratio(c["d2_teacher_max"], c["d2_rows"]),
                "d2_v1_max": _ratio(c["d2_v1_max"], c["d2_rows"]),
                "d2_teacher_mean_gap": _ratio(c["d2_teacher_gap_sum"], c["d2_rows"]),
                "d2_v1_mean_gap": _ratio(c["d2_v1_gap_sum"], c["d2_rows"]),
                "d3_unequal_of_all_rows": _ratio(unequal, c["rows"]),
                "d3_teacher_more_of_unequal": _ratio(c["d3_teacher_more"], unequal),
                "d3_mean_teacher_minus_v1": _ratio(
                    c["d3_teacher_minus_v1_sum"], c["d3_rows"]
                ),
                "r_of_all_rows": _ratio(c["r_rows"], c["rows"]),
                "r_teacher_genbutsu": _ratio(c["r_teacher_genbutsu"], c["r_rows"]),
                "r_v1_genbutsu": _ratio(c["r_v1_genbutsu"], c["r_rows"]),
            },
            "histograms": {
                "d1_max_types": {
                    str(x): self.hist["d1_max_types"][x]
                    for x in sorted(self.hist["d1_max_types"])
                },
                **{
                    k: {name: self.hist[k][name] for _, name in (*_GAP_BINS, (0, "9+"))}
                    for k in ("d2_teacher_gap", "d2_v1_gap")
                },
            },
            "conflict_choices": {
                k: {x: h[x] for x in ("genbutsu", "max_ukeire", "other")}
                for k, h in self.conflict.items()
            },
            "exploratory_min_shanten_strata": {
                k: {x: s[x] for x in ("rows", "teacher_max", "v1_max")}
                for k, s in self.strata.items()
            },
        }


def judge(overall: dict, games: list[dict], rule: Rule) -> dict:
    """C1-C3 on exact integers. Zero denominators fail. A recommendation, not approval."""
    c = overall["counts"]
    unequal = c["d3_teacher_more"] + c["d3_v1_more"]
    c1 = _at_least(unequal, c["rows"], rule.room_share)
    c2a = _at_least(
        c["d2_teacher_max"] - c["d2_v1_max"], c["d2_rows"], rule.max_rate_gap
    )
    c2b = _at_least(c["d3_teacher_more"], unequal, rule.teacher_more_share)
    higher = sum(
        g["counts"]["d2_teacher_max"] > g["counts"]["d2_v1_max"] for g in games
    )
    c3 = higher >= rule.min_games
    if c1 and c2a and c2b and c3:
        recommendation = "propose_ukeire_comparison"
    elif c1:
        recommendation = "hold_stage_c_no_teacher_alignment"
    else:
        recommendation = "hold_stage_c_little_room"
    conflicts = c["r_conflict"]
    caution = (
        None  # not applicable without a conflict row
        if conflicts == 0
        else _at_least(c["r_rows"], c["rows"], rule.caution_riichi_share)
        and _at_least(
            overall["conflict_choices"]["teacher"]["genbutsu"],
            conflicts,
            rule.caution_conflict_genbutsu,
        )
    )
    return {
        "c1_room": {"unequal_rows": unequal, "rows": c["rows"], "met": c1},
        "c2_direction": {
            "d2_teacher_minus_v1_max": c["d2_teacher_max"] - c["d2_v1_max"],
            "d2_rows": c["d2_rows"],
            "d3_teacher_more": c["d3_teacher_more"],
            "d3_unequal": unequal,
            "met": c2a and c2b,
        },
        "c3_consistency": {
            "games_teacher_higher": higher,
            "games": len(games),
            "met": c3,
        },
        "recommendation": recommendation,
        "riichi_genbutsu_caution": caution,
    }


def pair_contexts(examples, seen) -> list:
    """Pair each teacher row with the context observed at the same ordinal. Fail closed."""
    paired = []
    for e in examples:
        if not 0 <= e.ordinal < len(seen):
            raise Stop("teacher row has no observed context")
        d, teacher = seen[e.ordinal]
        if d.input.self_seat is not e.seat or training_row(d, teacher) != e.row:
            raise Stop("observed context does not match its teacher row")
        paired.append((e.row, d))
    return paired


def collect_game(game, raw_dir: Path, materialize_game, train_ids, check) -> tuple:
    """Reconstruct one TRAIN game through `_collect`; contexts only after it succeeds."""
    if game.game_id not in train_ids:
        raise Stop("only TRAIN games are reconstructed")
    seen = []

    def replay(g, observe):
        if g != game:
            raise Stop("replay asked for a different game")
        check()
        raw = (raw_dir / f"{g.game_id}.jsonl.gz").read_bytes()
        events = events_for(g.game_id, require_content(g, raw))

        def capture(obs):
            observe(obs)  # `_collect` checks identity first
            seen.append((obs.decision, obs.teacher_action))

        return materialize_game(
            events,
            game_id=g.game_id,
            target_seats=dict(g.teachers),
            game_mode=PLAN.game_mode,
            decision_observer=capture,
        )

    examples, summary = _collect(game, replay, "train")
    return pair_contexts(examples, seen), summary


def _git(repo: Path, *args) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, check=True, text=True
    ).stdout.strip()


def _check_environment(config: Config, materialization) -> dict:
    exp = config.expected
    module = Path(materialization.__file__).resolve()
    arena = Path(_git(module.parent, "rev-parse", "--show-toplevel")).resolve()
    if not module.is_relative_to(arena):
        raise Stop("Arena materializer is outside its checkout")
    relative = module.relative_to(arena).as_posix()
    # A tracked path: not a copy installed into an ignored venv inside the checkout.
    if (
        _git(arena, "ls-files", "--", relative) != relative
        or _git(arena, "rev-parse", "HEAD") != exp.arena_revision
        or _git(arena, "status", "--porcelain")
    ):
        raise Stop("Arena checkout is not the clean pinned revision")
    if version("riichienv") != exp.riichienv:
        raise Stop("RiichiEnv version differs")
    if _lisjong_native.SOURCE_REVISION != exp.native_source_revision:
        raise Stop("native source revision differs")
    extension = Path(
        importlib.import_module("_lisjong_native._lisjong_native").__file__
    )
    if extension.suffix not in (".so", ".pyd") or _file_digest(extension) != (
        exp.native_extension
    ):
        raise Stop("native extension differs from the recorded one")
    if _file_digest(riichi_safe_tiles.__file__) != exp.riichi_safe_tiles:
        raise Stop("lisjong riichi_safe_tiles differs from the pinned revision")
    return {
        "arena_revision": exp.arena_revision,
        "riichienv": exp.riichienv,
        "native_source_revision": exp.native_source_revision,
        "native_extension_sha256": exp.native_extension,
        "riichi_safe_tiles_sha256": exp.riichi_safe_tiles,
        "stage_a_result_sha256": exp.stage_a_result,
    }


def _check_stage_a(path: Path, config: Config) -> dict:
    if _file_digest(path) != config.expected.stage_a_result:
        raise Stop("stage A result differs from the recorded one")
    result = json.loads(path.read_bytes(), object_pairs_hook=_strict)
    if (
        result.get("schema") != stage_a.SCHEMA
        or result.get("status") != "completed"
        or result["config"]["sha256"] != config.stage_a.digest()
    ):
        raise Stop("not the completed stage A result for this config")
    return result


def _choices(worker, model: bytes, rows, limits: Limits, check) -> tuple[list, dict]:
    """The real v1 worker's choice per label-free request, as in stage A."""
    proc = ScoreProcess(worker, timeout=limits.score_timeout_seconds)
    chosen = []
    with proc:
        proc.write(model)
        proc.flush()
        if proc.readline(16) != b"READY1\n":
            raise WorkerError("worker did not accept the model")
        for row in rows:
            check()
            _, request, legal = split_row(row)
            if not request.startswith(b"D1 "):
                raise ValueError("label must not reach the worker")
            proc.write(request)
            proc.flush()
            chosen.append(parse_scores(proc.readline(8192), legal)[0])
    return chosen, proc.usage


UNVERIFIED = (
    "Visible ukeire counts public tiles only (own hand, melds, uncalled discards, dora"
    " indicators); not the live wall, other hands or future draws.",
    "Genbutsu is the intersection of riichi players' rivers only: safe against those"
    " riichi players, not against others. Passed tiles after a riichi are omitted"
    " (furiten/fixed-wait assumption unconfirmed for RiichiLab).",
    "C1-C3 measure agreement with the teachers for development; not playing strength."
    " TRAIN rows were used to fit v1.",
    "Stage B stays on hold; no shanten-difference feature is implied.",
    "VALIDATION games, raw logs, metadata and rows are not opened.",
)


def diagnose(
    run_dir: Path,
    stage_a_result: Path,
    raw_dir: Path,
    out: Path,
    worker,
    *,
    config: Config = CONFIG,
    materialize_game=None,
) -> dict:
    """Run once into a new directory. Every stop is final; nothing is retried."""
    from lisjong_arena.riichilab_source_pilot import materialization

    materialize_game = materialize_game or materialization.materialize_game
    fixed = config == CONFIG
    run_dir, raw_dir, out = (Path(p).resolve() for p in (run_dir, raw_dir, out))
    _check_output(out)
    if shutil.disk_usage(out.parent).free < config.limits.min_free_disk_bytes:
        raise Stop("free disk below the limit")
    meter = _Meter(config.limits)
    with meter.stage("preflight"):
        code = _provenance(worker, require_clean=fixed)
        checked = stage_a._check_inputs(run_dir, worker, config.stage_a)
        if fixed != (checked["record"]["data_kind"] == "riichilab"):
            raise Stop("real data only with the fixed config")
        saved_a = _check_stage_a(Path(stage_a_result), config)
        environment = _check_environment(config, materialization)
        _, games = load_manifest((run_dir / "manifest.json").read_bytes(), PLAN)
    out.mkdir()
    result = {
        "schema": SCHEMA,
        "status": "interrupted",
        "stop_reason": None,
        "config": {"fields": asdict(config), "sha256": config.digest()},
        "code": code,
        # Stage A recorded __init__.py as the native module; use the extension itself.
        "identity": {
            **{
                k: v
                for k, v in checked["identity"].items()
                if k != "native_module_sha256"
            },
            **environment,
        },
        "unverified": list(UNVERIFIED),
    }
    try:
        rows = (run_dir / "train.rows").read_bytes().splitlines(keepends=True)
        if len(rows) != config.stage_a.expected.train_rows_count:
            raise Stop("TRAIN row count differs")
        by_id = {g.game_id: g for g in games}
        entries = {g["game_id"]: g for g in checked["record"]["games"]}
        train_ids = frozenset(gid for _, gid, _ in checked["train_games"])
        paired, reconstruction, start = [], [], 0
        with meter.stage("reconstruct"):
            for index, gid, n in checked["train_games"]:
                pairs, summary = collect_game(
                    by_id[gid], raw_dir, materialize_game, train_ids, meter.check
                )
                entry = entries[gid]
                if summary.unresolved:
                    raise Stop("unresolved decisions in a TRAIN game")
                if [r for r, _ in pairs] != rows[start : start + n] or (
                    summary.decisions,
                    summary.forced,
                    summary.model_rows,
                    [list(u) for u in summary.unresolved],
                ) != (
                    entry["decisions"],
                    entry["forced"],
                    entry["model_rows"],
                    entry["unresolved"],
                ):
                    raise Stop("reconstructed rows differ from the saved TRAIN rows")
                paired.extend(pairs)
                reconstruction.append(
                    {
                        "index": index,
                        "game_id": gid,
                        "decisions": summary.decisions,
                        "forced": summary.forced,
                        "model_rows": summary.model_rows,
                    }
                )
                start += n
        model = (run_dir / "model.txt").read_bytes()
        with meter.stage("score"):
            chosen, meter.worker["score"] = _choices(
                worker, model, rows, config.limits, meter.check
            )
        with meter.stage("diagnose"):
            overall_a, overall_c, games_a, games_c, start = (
                stage_a.Tally(),
                UkeireTally(),
                [],
                [],
                0,
            )
            for index, gid, n in checked["train_games"]:
                ta, tc = stage_a.Tally(), UkeireTally()
                for (row, d), v1 in zip(
                    paired[start : start + n], chosen[start : start + n], strict=True
                ):
                    meter.check()
                    label, request, legal = split_row(row)
                    facts_a = stage_a.diagnose_row(label, request, v1)
                    _, hand, legal_ids = stage_a.parse_request(request)
                    shanten = stage_a.post_discard_shanten(hand, legal_ids)
                    facts_c = ukeire_facts(d, label, v1, shanten)
                    for tally in (ta, overall_a):
                        tally.add(facts_a)
                    for tally in (tc, overall_c):
                        tally.add(facts_a, facts_c)
                games_a.append({"index": index, "game_id": gid, **ta.document()})
                games_c.append({"index": index, "game_id": gid, **tc.document()})
                start += n
        if (overall_a.document(), games_a) != (saved_a["overall"], saved_a["games"]):
            raise Stop("stage A is not reproduced from the reconstructed rows")
        overall = overall_c.document()
        result.update(
            reconstruction=reconstruction,
            stage_a_reproduced=True,
            overall=overall,
            games=games_c,
            judgment=judge(overall, games_c, config.rule),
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
    if result["status"] != "completed":
        raise Stop(result["stop_reason"])
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -B -m scripts.diagnose_ukeire")
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("stage_a_result", type=Path)
    parser.add_argument("raw_dir", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--worker", type=Path, required=True)
    args = parser.parse_args(argv)
    started = time.monotonic()
    result = diagnose(
        args.run_dir,
        args.stage_a_result,
        args.raw_dir,
        args.out,
        (str(args.worker.resolve()),),
    )
    print(
        json.dumps(
            {
                "status": result["status"],
                "config_sha256": result["config"]["sha256"],
                "judgment": result["judgment"],
                "wall_seconds": time.monotonic() - started,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
