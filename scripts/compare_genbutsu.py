"""Issue #15: discard v1 versus v2 (v1 + one riichi genbutsu flag) on the fixed ten games.

Plan v0 (#15 issuecomment-7665605406) with the review (issuecomment-7665633004).
See docs/genbutsu-comparison.md. One run, three phases; every stop is final.

0. Preflight and reproduction, TRAIN only. The saved run, the old v1 release worker and
   the stage A / C results must match their fixed identities. The eight TRAIN games
   are reconstructed through the stage C path; each `T2` row must project back onto the
   saved `T1` row byte for byte. The new worker must answer the saved v1 model exactly
   as the old worker does, refit v1 to the saved model bytes, reproduce the recorded
   TRAIN metrics and the whole stage C result.
1. TRAIN. Full v1 and v2 fits, then leave-one-game-out (LOGO) over the eight games,
   both versions from zero in the original row order. Gate L1-L3. VALIDATION is not
   read, hashed, reconstructed or scored unless every gate holds.
2. VALIDATION, only after L1-L3: reconstruct the two games, reproduce v1's recorded
   VALIDATION metrics, score v1 and v2 and apply V0-V3.

The result recommends only. It is not an adoption, a Development designation or a
strength claim. Linux only (`resource`).
"""

import argparse
import json
import math
import re
import shutil
import sys
import tempfile
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from hashlib import sha256
from pathlib import Path

from lisjong.belief.riichi_safe_tiles import derive_riichi_safe_tiles

from adapters.discard_policy import (
    C0,
    C2,
    C3,
    V1,
    V2,
    _action,
    _request,
    genbutsu_kinds,
    parse_scores,
    request_v2,
    training_row_v2,
)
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
    evaluate,
    load_manifest,
    split_row,
)
from adapters.worker import ScoreProcess, WorkerError, fit_model
from scripts import diagnose_shanten as stage_a
from scripts import diagnose_ukeire as stage_c

SCHEMA = "lisjong-learning-genbutsu-comparison-v1"
_SHA256 = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class Expected:
    """Identities beyond stage C's, fixed before any reconstruction (#1 and #12 records)."""

    stage_c_result: str = (
        "45b00fe65e0fdfbcc27c9365a8a5d2b893d2ee5b4ee746f7a834020bd9410735"
    )
    # Read only in phase 2, after L1-L3. run.json (pinned by stage A) records the same.
    validation_rows: str = (
        "759a5edd539529fe43faa04bd80671d98cb608280fbc173005e4733355968ec0"
    )
    validation_games: int = 2
    validation_rows_count: int = 817


@dataclass(frozen=True)
class Limits:
    """Field names match `adapters.run._Meter`. Fit limits as in the initial plan."""

    max_run_seconds: float = 900
    max_host_rss_bytes: int = 2 << 30
    score_timeout_seconds: float = 5
    max_output_bytes: int = 1 << 20  # result.json alone
    max_run_bytes: int = (
        64 << 20
    )  # the whole output directory, LOGO temporaries included
    min_free_disk_bytes: int = 1 << 30
    fit_timeout_seconds: float = 60
    fit_cpu_seconds: int = 60
    fit_memory_bytes: int = 1 << 30


@dataclass(frozen=True)
class Rule:
    """Pre-registered gates. Development investment checks, not statistical tests."""

    # L3: LOGO folds whose G-row cross-entropy strictly improves (G = 0 never does).
    logo_min_folds: int = 6
    # V0: minimum G rows in VALIDATION (a floor, not a power guarantee).
    min_validation_g_rows: int = 30
    # V3: no-threat (Z0) rows: mean cross-entropy increase at most this many nats...
    z0_max_loss_increase: float = 0.02
    # ...and teacher agreement drop at most this fraction of the Z0 rows.
    z0_max_agreement_drop: tuple[int, int] = (2, 100)


@dataclass(frozen=True)
class Config:
    stage_c: stage_c.Config = field(default_factory=lambda: stage_c.CONFIG)
    expected: Expected = field(default_factory=Expected)
    limits: Limits = field(default_factory=Limits)
    rule: Rule = field(default_factory=Rule)

    def digest(self) -> str:
        return _json_digest(asdict(self))


CONFIG = Config()
STRATA = ("Z0", "Z1", "Z2", "G")


def split_row_v2(row: bytes) -> tuple[int, bytes, list[int], frozenset[int]]:
    """Label, label-free `D2` request, legal action IDs and genbutsu kinds of a T2 row."""
    head, label, request = row.split(b" ", 2)
    fields = request.split()
    if head != b"T2" or not request.endswith(b"\n") or fields[:1] != [b"D2"]:
        raise ValueError("not a v2 training row")
    if len(fields) != 5:
        raise ValueError("not a v2 training row")
    legal = [int(v) for v in fields[3].split(b",")]
    safe = (
        frozenset() if fields[4] == b"-" else frozenset(map(int, fields[4].split(b",")))
    )
    if int(label) not in legal:
        raise ValueError("teacher outside the legal set")
    return int(label), request, legal, safe


def project_v1(row: bytes) -> bytes:
    """The `T1` row a `T2` row extends: drop the genbutsu field, rename the tags."""
    head, label, tag, draw, hand, legal, _ = row.split(b" ")
    if (head, tag) != (V2.label.strip(), V2.request.strip()):
        raise ValueError("not a v2 training row")
    return b" ".join(
        (V1.label.strip(), label, V1.request.strip(), draw, hand, legal)
    ) + (b"\n")


def stratum(d, legal, safe: frozenset[int]) -> str:
    """Z0 no other riichi player; Z1 none of the legal kinds is genbutsu; Z2 all are;
    G the flag differs between candidates (the only rows the flag can act on)."""
    if not derive_riichi_safe_tiles(d.input).by_riichi_player:
        if safe:
            raise Stop("genbutsu kinds without a riichi player")
        return "Z0"
    flags = {stage_a._base(a // 2) in safe for a in legal}
    if flags == {False}:
        return "Z1"
    return "Z2" if flags == {True} else "G"


@dataclass(frozen=True)
class Row:
    game: int  # split-order index within its split
    label: int
    v1: bytes  # the saved T1 row
    v2: bytes
    legal: tuple[int, ...]
    safe: frozenset[int]
    stratum: str
    context: object  # DecisionContext; in memory only, never written


def _flags(row: Row, action: int) -> bool:
    return stage_a._base(action // 2) in row.safe


def reconstruct(games, rows, entries, by_id, raw_dir, materialize, allowed, check):
    """Rebuild the given games via stage C's path; rows must equal the saved ones."""
    out, record, start = [], [], 0
    for index, gid, n in games:
        pairs, summary = stage_c.collect_game(
            by_id[gid], raw_dir, materialize, allowed, check
        )
        entry = entries[gid]
        if summary.unresolved:
            raise Stop("unresolved decisions in a reconstructed game")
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
            raise Stop("reconstructed rows differ from the saved rows")
        for row, d in pairs:
            check()
            label, _, legal = split_row(row)
            teacher = {_action(a): a for a in d.legal_actions}[label]
            v2 = training_row_v2(d, teacher)
            if v2 is None or project_v1(v2) != row:
                raise Stop("v2 row does not project onto the saved v1 row")
            label2, _, legal2, safe = split_row_v2(v2)
            if (label2, legal2) != (label, legal) or safe != genbutsu_kinds(d):
                raise Stop("v2 row disagrees with its context")
            out.append(
                Row(
                    index,
                    label,
                    row,
                    v2,
                    tuple(legal),
                    safe,
                    stratum(d, legal, safe),
                    d,
                )
            )
        record.append(
            {
                "index": index,
                "game_id": gid,
                "decisions": summary.decisions,
                "forced": summary.forced,
                "model_rows": summary.model_rows,
            }
        )
        start += n
    return out, record


def responses(
    worker, model: bytes, requests, limits: Limits, check
) -> tuple[list, dict]:
    """Raw `S1` lines for label-free requests of the model's own version."""
    tag = next(
        (v.request for v in (V2, C0, C2, C3) if model.startswith(v.model)), V1.request
    )
    proc = ScoreProcess(worker, timeout=limits.score_timeout_seconds)
    lines = []
    with proc:
        proc.write(model)
        proc.flush()
        if proc.readline(16) != b"READY1\n":
            raise WorkerError("worker did not accept the model")
        for request in requests:
            check()
            if not request.startswith(tag):
                raise ValueError("label or other version must not reach the worker")
            proc.write(request)
            proc.flush()
            lines.append(proc.readline(8192))
    return lines, proc.usage


def _loss(scores: dict[int, float], label: int) -> float:
    """Softmax cross-entropy, nats: the exact expression of `adapters.run.evaluate`."""
    top = max(scores.values())
    lse = top + math.log(math.fsum(math.exp(v - top) for v in scores.values()))
    return lse - scores[label]


@dataclass(frozen=True)
class Scored:
    choices: tuple[int, ...]
    losses: tuple[float, ...]


def score(worker, model: bytes, rows: list[Row], limits, check, usage: dict) -> Scored:
    v2 = model.startswith(V2.model)
    requests = [split_row_v2(r.v2)[1] if v2 else split_row(r.v1)[1] for r in rows]
    lines, usage["usage"] = responses(worker, model, requests, limits, check)
    choices, losses = [], []
    for row, line in zip(rows, lines, strict=True):
        best, scores = parse_scores(line, row.legal)
        choices.append(best)
        losses.append(_loss(scores, row.label))
    return Scored(tuple(choices), tuple(losses))


def _mean(values) -> float | None:
    values = list(values)
    return math.fsum(values) / len(values) if values else None


def metrics(rows: list[Row], s: Scored, keep, ref: Scored | None = None) -> dict:
    """Rows, mean cross-entropy, teacher agreement and changes against `ref`."""
    idx = [i for i, r in enumerate(rows) if keep(r)]
    out = {
        "rows": len(idx),
        "loss": _mean(s.losses[i] for i in idx),
        "agreement": sum(s.choices[i] == rows[i].label for i in idx),
    }
    if ref is not None:
        out["changed_vs_v1"] = sum(s.choices[i] != ref.choices[i] for i in idx)
    return out


def by_stratum(rows, models: dict[str, Scored]) -> dict:
    groups = {name: (lambda r, n=name: r.stratum == n) for name in STRATA}
    groups["all"] = lambda r: True
    return {
        g: {
            "rows": sum(map(keep, rows)),
            **{
                m: metrics(rows, s, keep, None if m == "v1" else models["v1"])
                for m, s in models.items()
            },
        }
        for g, keep in groups.items()
    }


def genbutsu_choices(rows, models: dict[str, Scored]) -> dict:
    """Riichi rows: genbutsu-legal rows, genbutsu choices; G rows: teacher x model table."""
    riichi = [i for i, r in enumerate(rows) if r.stratum != "Z0"]
    legal = [i for i in riichi if any(_flags(rows[i], a) for a in rows[i].legal)]
    g = [i for i in riichi if rows[i].stratum == "G"]
    out = {
        "r_rows": len(riichi),
        "r_genbutsu_legal": len(legal),
        "g_rows": len(g),
        "teacher": {
            "r_genbutsu": sum(_flags(rows[i], rows[i].label) for i in riichi),
            "g_genbutsu": sum(_flags(rows[i], rows[i].label) for i in g),
        },
    }
    for m, s in models.items():
        table = Counter(
            (_flags(rows[i], rows[i].label), _flags(rows[i], s.choices[i])) for i in g
        )
        out[m] = {
            "r_genbutsu": sum(_flags(rows[i], s.choices[i]) for i in riichi),
            "g_genbutsu": sum(_flags(rows[i], s.choices[i]) for i in g),
            # teacher genbutsu? x model genbutsu? on G rows
            "g_teacher_x_model": {
                f"{'tg' if t else 'tn'}_{'mg' if v else 'mn'}": table[(t, v)]
                for t in (True, False)
                for v in (True, False)
            },
        }
    return out


def efficiency(rows, models: dict[str, Scored], check) -> dict:
    """Minimum-shanten and maximum-visible-ukeire choices (stage A / C definitions).

    Conflict rows: genbutsu legal, no maximum-ukeire action is genbutsu (stage C).
    Each model's genbutsu flag on every row must agree with stage C's genbutsu test.
    """
    out = {"min_shanten": Counter(), "g_min_shanten": Counter(), "conflict": {}}
    conflict = {k: Counter() for k in ("teacher", *models)}
    rows_in_conflict = 0
    for i, r in enumerate(rows):
        check()
        _, request, _ = split_row(r.v1)
        _, hand, legal = stage_a.parse_request(request)
        shanten = stage_a.post_discard_shanten(hand, legal)
        low = min(shanten.values())
        teacher_min = shanten[r.label] == low
        out["min_shanten"]["teacher"] += teacher_min
        out["g_min_shanten"]["teacher"] += teacher_min and r.stratum == "G"
        for name, s in models.items():
            chosen = s.choices[i]
            f = stage_c.ukeire_facts(r.context, r.label, chosen, shanten)
            if (
                f.riichi != (r.stratum != "Z0")
                or f.genbutsu_legal != any(_flags(r, a) for a in r.legal)
                or f.teacher_genbutsu != _flags(r, r.label)
                or f.v1_genbutsu != _flags(r, chosen)
            ):
                raise Stop("genbutsu flag disagrees with the stage C definition")
            is_min = shanten[chosen] == low
            out["min_shanten"][name] += is_min
            out["g_min_shanten"][name] += is_min and r.stratum == "G"
            if f.conflict:
                conflict[name][f.v1_conflict_choice] += 1
                if name == "v1":
                    conflict["teacher"][f.teacher_conflict_choice] += 1
                    rows_in_conflict += 1
    keys = ("genbutsu", "max_ukeire", "other")
    return {
        "rows": len(rows),
        "g_rows": sum(r.stratum == "G" for r in rows),
        "min_shanten": {k: out["min_shanten"][k] for k in ("teacher", *models)},
        "g_min_shanten": {k: out["g_min_shanten"][k] for k in ("teacher", *models)},
        "conflict_rows": rows_in_conflict,
        "conflict_choices": {k: {x: c[x] for x in keys} for k, c in conflict.items()},
    }


def inference_cost(rows: list[Row], check) -> dict:
    """Host-side request building, v1 versus v2, on the same contexts (wall seconds)."""
    spent = {"v1": 0.0, "v2": 0.0}
    size = {"v1": [], "v2": []}
    for r in rows:
        check()
        for name, build in (("v1", _request), ("v2", request_v2)):
            started = time.perf_counter()
            request, _ = build(r.context)
            spent[name] += time.perf_counter() - started
            size[name].append(len(request))
    return {
        "rows": len(rows),
        **{
            name: {
                "host_seconds": spent[name],
                "max_request_bytes": max(size[name], default=0),
                "mean_request_bytes": _mean(size[name]),
            }
            for name in spent
        },
    }


def weights(model: bytes) -> list[float]:
    return [float(v) for v in model.split()[1:]]


def hybrid(v1: bytes, v2: bytes) -> bytes:
    """v1's eight weights with v2's w9: the flag's direct effect, apart from refitting."""
    a, b = v1.split(), v2.split()
    if (a[0], b[0], len(a), len(b)) != (V1.model.strip(), V2.model.strip(), 9, 10):
        raise ValueError("unexpected model encodings")
    return b" ".join((b[0], *a[1:], b[9])) + b"\n"


def fold_metrics(held: list[Row], v1: Scored, v2: Scored) -> tuple[dict, dict]:
    """One LOGO fold on its held-out game. G-row losses are pooled row-weighted."""
    g = [i for i, r in enumerate(held) if r.stratum == "G"]
    losses = {name: [s.losses[i] for i in g] for name, s in (("v1", v1), ("v2", v2))}
    v1g, v2g = _mean(losses["v1"]), _mean(losses["v2"])
    return {
        "heldout_rows": len(held),
        "g_rows": len(g),
        "v1_g_loss": v1g,
        "v2_g_loss": v2g,
        "improved": bool(g) and v2g < v1g,  # a fold without G rows never improves
        "v1_loss": _mean(v1.losses),
        "v2_loss": _mean(v2.losses),
        "v1_g_agreement": sum(v1.choices[i] == held[i].label for i in g),
        "v2_g_agreement": sum(v2.choices[i] == held[i].label for i in g),
    }, losses


def judge_train(w9: float, folds: list[dict], pooled: dict, rule: Rule) -> dict:
    """L1-L3. A zero G denominator never passes."""
    l1 = w9 > 0
    g = pooled["g_rows"]
    l2 = g > 0 and pooled["v2_g_loss"] < pooled["v1_g_loss"]
    improved = sum(f["improved"] for f in folds)
    l3 = improved >= rule.logo_min_folds
    return {
        "l1_w9": {"w9": w9, "met": l1},
        "l2_pooled_g_loss": {**pooled, "met": l2},
        "l3_folds": {
            "improved": improved,
            "folds": len(folds),
            "required": rule.logo_min_folds,
            "met": l3,
        },
        "met": l1 and l2 and l3,
    }


def judge_validation(strata: dict, rule: Rule) -> dict:
    """V0-V3 on VALIDATION. Recommends only; zero denominators never pass."""
    g, z0, everything = strata["G"], strata["Z0"], strata["all"]
    v0 = g["rows"] >= rule.min_validation_g_rows
    v1 = (
        g["rows"] > 0
        and g["v2"]["loss"] < g["v1"]["loss"]
        and g["v2"]["agreement"] >= g["v1"]["agreement"]
    )
    v2 = everything["rows"] > 0 and everything["v2"]["loss"] < everything["v1"]["loss"]
    num, den = rule.z0_max_agreement_drop
    v3 = (
        z0["rows"] > 0
        and z0["v2"]["loss"] - z0["v1"]["loss"] <= rule.z0_max_loss_increase
        and (z0["v1"]["agreement"] - z0["v2"]["agreement"]) * den <= num * z0["rows"]
    )
    if not v0:
        recommendation = "inconclusive_validation_support"
    elif not v1:
        recommendation = "hold_no_validation_effect"
    elif not (v2 and v3):
        recommendation = "hold_local_gain_with_side_effect"
    else:
        recommendation = "propose_play_comparison_plan"
    return {
        "v0_support": {"g_rows": g["rows"], "met": v0},
        "v1_target": {"met": v1},
        "v2_overall": {"met": v2},
        "v3_no_threat": {"z0_rows": z0["rows"], "met": v3},
        "recommendation": recommendation,
    }


UNVERIFIED = (
    "Agreement with the teachers on development data; not playing strength, deal-in"
    " rate or the cause of D18 deal-ins.",
    "Genbutsu is the intersection of other riichi players' rivers: safe against those"
    " players only. Passed tiles after a riichi are omitted. 0 means unknown, not danger.",
    "#12 chose this feature from TRAIN observations: LOGO is not an independent test.",
    "VALIDATION v1 metrics were measured in #1; it is reserved, not unopened test data.",
    "Two VALIDATION games: no statistical superiority claim; G rows are few.",
    "The model route covers pre-riichi turns with a draw and only discard options.",
)


def _artifact(out: Path, name: str) -> dict:
    return {"sha256": _file_digest(out / name), "bytes": (out / name).stat().st_size}


def _run_bytes(out: Path) -> int:
    return sum(p.stat().st_size for p in out.rglob("*") if p.is_file())


def compare(
    run_dir: Path,
    stage_a_result: Path,
    stage_c_result: Path,
    raw_dir: Path,
    out: Path,
    worker,
    old_worker,
    *,
    worker_sha256: str,
    config: Config = CONFIG,
    materialize_game=None,
) -> dict:
    """Run once into a new directory. Every stop is final; nothing is retried."""
    from lisjong_arena.riichilab_source_pilot import materialization

    materialize_game = materialize_game or materialization.materialize_game
    fixed = config == CONFIG
    limits, rule = config.limits, config.rule
    run_dir, raw_dir, out = (Path(p).resolve() for p in (run_dir, raw_dir, out))
    stage_a_result, stage_c_result = Path(stage_a_result), Path(stage_c_result)
    _check_output(out)
    if shutil.disk_usage(out.parent).free < limits.min_free_disk_bytes:
        raise Stop("free disk below the limit")
    meter = _Meter(limits)
    check = meter.check

    def disk():
        """After every written artifact or fit: the whole output directory's size."""
        meter.check()
        if _run_bytes(out) > limits.max_run_bytes:
            raise Stop("output directory exceeds the disk limit")

    with meter.stage("preflight"):
        if type(worker_sha256) is not str or not _SHA256.fullmatch(worker_sha256):
            raise Stop("the new worker's SHA-256 must be fixed in advance")
        if _file_digest(worker[0]) != worker_sha256:
            raise Stop("new worker differs from the fixed identity")
        code = _provenance(worker, require_clean=fixed)
        # Old v1 worker, saved run and stage A identities: stage A's own checks.
        checked = stage_a._check_inputs(run_dir, old_worker, config.stage_c.stage_a)
        if fixed != (checked["record"]["data_kind"] == "riichilab"):
            raise Stop("real data only with the fixed config")
        saved_a = stage_c._check_stage_a(stage_a_result, config.stage_c)
        if _file_digest(stage_c_result) != config.expected.stage_c_result:
            raise Stop("stage C result differs from the recorded one")
        saved_c = json.loads(stage_c_result.read_bytes(), object_pairs_hook=_strict)
        if (
            saved_c.get("schema") != stage_c.SCHEMA
            or saved_c.get("status") != "completed"
            or saved_c["config"]["sha256"] != config.stage_c.digest()
        ):
            raise Stop("not the completed stage C result for this config")
        environment = stage_c._check_environment(config.stage_c, materialization)
        record = checked["record"]
        files = record["files"]
        if files["validation.rows"]["sha256"] != config.expected.validation_rows:
            raise Stop("run.json names another validation.rows")
        _, games = load_manifest((run_dir / "manifest.json").read_bytes(), PLAN)
        inputs = {
            "run.json": run_dir / "run.json",
            **{n: run_dir / n for n in ("manifest.json", "train.rows", "model.txt")},
            "stage_a_result": stage_a_result,
            "stage_c_result": stage_c_result,
            "old_worker": Path(old_worker[0]),
            "new_worker": Path(worker[0]),
        }
        before = {k: _file_digest(p) for k, p in inputs.items()}
    out.mkdir()
    result = {
        "schema": SCHEMA,
        "status": "interrupted",
        "stop_reason": None,
        "config": {"fields": asdict(config), "sha256": config.digest()},
        "code": code,
        "identity": {
            **{
                k: v
                for k, v in checked["identity"].items()
                if k not in ("native_module_sha256", "worker_sha256")
            },
            **environment,
            "stage_c_result_sha256": config.expected.stage_c_result,
            "validation_rows_sha256": config.expected.validation_rows,
            "old_worker_sha256": checked["identity"]["worker_sha256"],
            "new_worker_sha256": worker_sha256,
        },
        "unverified": list(UNVERIFIED),
        "validation": {"opened": False},
    }
    try:
        by_id = {g.game_id: g for g in games}
        entries = {g["game_id"]: g for g in record["games"]}
        model_v1 = (run_dir / "model.txt").read_bytes()
        train_games = checked["train_games"]
        train_rows = (run_dir / "train.rows").read_bytes().splitlines(keepends=True)
        if len(train_rows) != config.stage_c.stage_a.expected.train_rows_count:
            raise Stop("TRAIN row count differs")

        # ---- phase 0: reproduction (TRAIN only) ----
        with meter.stage("reconstruct_train"):
            train, result["reconstruction"] = reconstruct(
                train_games,
                train_rows,
                entries,
                by_id,
                raw_dir,
                materialize_game,
                frozenset(gid for _, gid, _ in train_games),
                check,
            )
        _create(out / "train.v2.rows", b"".join(r.v2 for r in train))
        disk()
        with meter.stage("reproduce_v1"):
            requests = [split_row(r)[1] for r in train_rows]
            old_lines, meter.worker["old_worker_score"] = responses(
                old_worker, model_v1, requests, limits, check
            )
            new_lines, meter.worker["new_worker_score_v1"] = responses(
                worker, model_v1, requests, limits, check
            )
            if old_lines != new_lines:
                raise Stop("new worker answers the saved v1 model differently")
            meter.worker["fit_v1_full"] = {}
            refit = fit_model(
                worker,
                train_rows,
                out / "model.v1.refit.txt",
                timeout=limits.fit_timeout_seconds,
                cpu_seconds=limits.fit_cpu_seconds,
                memory_bytes=limits.fit_memory_bytes,
                usage=meter.worker["fit_v1_full"],
            )
            disk()
            if refit != model_v1:
                raise Stop("new worker does not refit the saved v1 model")
            meter.worker["evaluate_train_v1"] = {}
            plan = checked["plan"]
            train_metrics = evaluate(
                worker,
                model_v1,
                {"train": train_rows},
                plan,
                check,
                meter.worker["evaluate_train_v1"],
            )
            if train_metrics["train"] != record["metrics"]["train"]:
                raise Stop("TRAIN v1 metrics are not reproduced")
        scored_v1 = Scored(
            tuple(parse_scores(line, r.legal)[0] for line, r in zip(new_lines, train)),
            tuple(
                _loss(parse_scores(line, r.legal)[1], r.label)
                for line, r in zip(new_lines, train)
            ),
        )
        with meter.stage("reproduce_stage_c"):
            overall, docs, start = stage_c.UkeireTally(), [], 0
            for index, gid, n in train_games:
                tally = stage_c.UkeireTally()
                for r, chosen in zip(
                    train[start : start + n], scored_v1.choices[start : start + n]
                ):
                    check()
                    _, request, _ = split_row(r.v1)
                    facts_a = stage_a.diagnose_row(r.label, request, chosen)
                    _, hand, legal = stage_a.parse_request(request)
                    shanten = stage_a.post_discard_shanten(hand, legal)
                    facts_c = stage_c.ukeire_facts(r.context, r.label, chosen, shanten)
                    for t in (tally, overall):
                        t.add(facts_a, facts_c)
                docs.append({"index": index, "game_id": gid, **tally.document()})
                start += n
            if (overall.document(), docs) != (saved_c["overall"], saved_c["games"]):
                raise Stop("stage C is not reproduced")
        result["reproduction"] = {
            "train_rows_byte_identical": True,
            "v2_projects_onto_v1": True,
            "old_and_new_worker_s1_identical_rows": len(new_lines),
            "v1_refit_model_sha256": sha256(refit).hexdigest(),
            "train_metrics_v1": train_metrics["train"],
            "stage_c_reproduced": True,
            "stage_a_result_sha256": _file_digest(stage_a_result),
            "stage_a_rows": saved_a["overall"]["rows"],
        }

        # ---- phase 1: TRAIN fits, LOGO and the gate ----
        fit_args = dict(
            timeout=limits.fit_timeout_seconds,
            cpu_seconds=limits.fit_cpu_seconds,
            memory_bytes=limits.fit_memory_bytes,
        )
        with meter.stage("fit_v2_full"):
            meter.worker["fit_v2_full"] = {}
            model_v2 = fit_model(
                worker,
                [r.v2 for r in train],
                out / "model.v2.txt",
                usage=meter.worker["fit_v2_full"],
                version=V2,
                **fit_args,
            )
            disk()
        with meter.stage("inference_cost"):
            result["train"] = {"inference_cost": inference_cost(train, check)}
        with meter.stage("score_train"):
            usage = {}
            scored_v2 = score(worker, model_v2, train, limits, check, usage)
            meter.worker["score_train_v2"] = usage["usage"]
            models = {"v1": scored_v1, "v2": scored_v2}
            result["train"] |= {
                "weights": {"v1": weights(model_v1), "v2": weights(model_v2)},
                "in_sample_by_stratum": by_stratum(train, models),
                "genbutsu": genbutsu_choices(train, models),
                "efficiency": efficiency(train, models, check),
            }
        with meter.stage("logo"):
            folds, pooled = [], {"v1": [], "v2": []}
            with tempfile.TemporaryDirectory(dir=out, prefix="logo-") as tmp:
                for index, gid, _ in train_games:
                    held = [r for r in train if r.game == index]
                    rest = [r for r in train if r.game != index]
                    fold = {"index": index, "game_id": gid}
                    scored = {}
                    for name, version, key in (("v1", V1, "v1"), ("v2", V2, "v2")):
                        fit_rows = [getattr(r, key) for r in rest]
                        usage = meter.worker.setdefault(f"fit_logo_{index}_{name}", {})
                        model = fit_model(
                            worker,
                            fit_rows,
                            Path(tmp, f"{index}.{name}"),
                            usage=usage,
                            version=version,
                            **fit_args,
                        )
                        disk()
                        fold[f"{name}_fit_rows_sha256"] = sha256(
                            b"".join(fit_rows)
                        ).hexdigest()
                        fold[f"{name}_model_sha256"] = sha256(model).hexdigest()
                        if name == "v2":
                            fold["w9"] = weights(model)[8]
                        s_usage = {}
                        scored[name] = score(
                            worker, model, held, limits, check, s_usage
                        )
                        meter.worker[f"score_logo_{index}_{name}"] = s_usage["usage"]
                    doc, losses = fold_metrics(held, scored["v1"], scored["v2"])
                    for name in ("v1", "v2"):
                        pooled[name] += losses[name]
                    folds.append({**fold, "fit_rows": len(rest), **doc})
            pooled_doc = {
                "g_rows": len(pooled["v1"]),
                "v1_g_loss": _mean(pooled["v1"]),
                "v2_g_loss": _mean(pooled["v2"]),
            }
            gate = judge_train(weights(model_v2)[8], folds, pooled_doc, rule)
        result["logo"] = {"folds": folds}
        result["judgment"] = {"train_gate": gate}

        # ---- phase 2: VALIDATION only after L1-L3 ----
        if not gate["met"]:
            result["judgment"]["recommendation"] = "hold_not_learned_on_train"
        else:
            entries_v = [g for g in record["games"] if g["split"] == "validation"]
            valid_games = [
                (i, g["game_id"], g["model_rows"]) for i, g in enumerate(entries_v)
            ]
            if len(valid_games) != config.expected.validation_games or sum(
                n for *_, n in valid_games
            ) != (config.expected.validation_rows_count):
                raise Stop("VALIDATION game boundaries differ")
            path = run_dir / "validation.rows"
            result["validation"] = {"opened": True}  # from the first read (its hash)
            inputs["validation.rows"] = path
            before["validation.rows"] = _file_digest(path)
            if before["validation.rows"] != config.expected.validation_rows:
                raise Stop("validation.rows differs from the fixed identity")
            valid_rows = path.read_bytes().splitlines(keepends=True)
            with meter.stage("reconstruct_validation"):
                valid, result["validation"]["reconstruction"] = reconstruct(
                    valid_games,
                    valid_rows,
                    entries,
                    by_id,
                    raw_dir,
                    materialize_game,
                    frozenset(gid for _, gid, _ in valid_games),
                    check,
                )
            if len(valid) != len(valid_rows):
                raise Stop("VALIDATION row count differs")
            _create(out / "validation.v2.rows", b"".join(r.v2 for r in valid))
            disk()
            with meter.stage("score_validation"):
                meter.worker["evaluate_validation_v1"] = {}
                valid_metrics = evaluate(
                    worker,
                    model_v1,
                    {"validation": valid_rows},
                    plan,
                    check,
                    meter.worker["evaluate_validation_v1"],
                )
                if valid_metrics["validation"] != record["metrics"]["validation"]:
                    raise Stop("VALIDATION v1 metrics are not reproduced")
                model_h = hybrid(model_v1, model_v2)
                _create(out / "model.hybrid.txt", model_h)
                disk()
                models = {}
                for name, model in (
                    ("v1", model_v1),
                    ("v2", model_v2),
                    ("v1_w9", model_h),
                ):
                    usage = {}
                    models[name] = score(worker, model, valid, limits, check, usage)
                    meter.worker[f"score_validation_{name}"] = usage["usage"]
                # Same rows, same expression: the per-row mean must be the recorded one.
                if _mean(models["v1"].losses) != valid_metrics["validation"]["loss"]:
                    raise Stop("per-row VALIDATION loss disagrees with evaluate")
                strata = by_stratum(valid, models)
                games_doc = []
                for index, gid, _ in valid_games:
                    sub = [i for i, r in enumerate(valid) if r.game == index]
                    rows_k = [valid[i] for i in sub]
                    sub_models = {
                        m: Scored(
                            tuple(s.choices[i] for i in sub),
                            tuple(s.losses[i] for i in sub),
                        )
                        for m, s in models.items()
                    }
                    games_doc.append(
                        {
                            "index": index,
                            "game_id": gid,
                            "by_stratum": by_stratum(rows_k, sub_models),
                        }
                    )
                g_idx = [i for i, r in enumerate(valid) if r.stratum == "G"]
                result["validation"].update(
                    metrics_v1_reproduced=valid_metrics["validation"],
                    by_stratum=strata,
                    games=games_doc,
                    genbutsu=genbutsu_choices(valid, models),
                    efficiency=efficiency(valid, models, check),
                    g_choice_changes=sum(
                        models["v2"].choices[i] != models["v1"].choices[i]
                        for i in g_idx
                    ),
                )
            result["judgment"]["validation"] = judge_validation(strata, rule)
            result["judgment"]["recommendation"] = result["judgment"]["validation"][
                "recommendation"
            ]
        after = {k: _file_digest(p) for k, p in inputs.items()}
        if after != before:
            raise Stop("an input changed during the run")
        result["inputs_unchanged"] = sorted(after)
        result["status"] = "completed"
    except Exception as error:  # any failure stops the comparison
        result["status"] = "stopped"
        result["stop_reason"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        result["artifacts"] = {
            p.name: _artifact(out, p.name) for p in sorted(out.iterdir()) if p.is_file()
        }
        result["resources"] = meter.report(out)
        data = json.dumps(result, indent=2, sort_keys=True).encode()
        if len(data) > limits.max_output_bytes:
            # Keep whether VALIDATION was opened: the access boundary stays auditable.
            result = {k: result[k] for k in ("schema", "config", "resources")} | {
                "validation": {"opened": result["validation"]["opened"]},
                "status": "stopped",
                "stop_reason": "Stop: output too large",
                "stop_reason_before": result["stop_reason"],
            }
            data = json.dumps(result, indent=2, sort_keys=True).encode()
        _create(out / "result.json", data)
    if result["status"] != "completed":
        raise Stop(result["stop_reason"])
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -B -m scripts.compare_genbutsu")
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("stage_a_result", type=Path)
    parser.add_argument("stage_c_result", type=Path)
    parser.add_argument("raw_dir", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--worker", type=Path, required=True)
    parser.add_argument("--worker-sha256", required=True)
    parser.add_argument("--old-worker", type=Path, required=True)
    args = parser.parse_args(argv)
    started = time.monotonic()
    result = compare(
        args.run_dir,
        args.stage_a_result,
        args.stage_c_result,
        args.raw_dir,
        args.out,
        (str(args.worker.resolve()),),
        (str(args.old_worker.resolve()),),
        worker_sha256=args.worker_sha256,
    )
    print(
        json.dumps(
            {
                "status": result["status"],
                "config_sha256": result["config"]["sha256"],
                "judgment": result["judgment"],
                "validation_opened": result["validation"]["opened"],
                "wall_seconds": time.monotonic() - started,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
