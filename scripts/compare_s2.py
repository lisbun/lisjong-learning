"""Issue #25 S2: strong-bot teachers, training volume and one tanyao column. Run once.

The plan is S2 v1 of Issue #24, its review (B1-B4) and Issue #25; see
docs/s2-teacher-volume.md. Exploratory imitation on development games: cross-entropy is
not playing strength, and no adoption or Development claim follows. A run on the real
games needs its own approval.

0. Identities: revisions, workers, the #399 manifest, the #19 C2 model (M0), the #1 run.
1. G rows of the 176 games (`s2_data`), the fixed split, floors and nested subsets; the
   1,325 old rows are rebuilt and must be #19's, byte for byte. Dependence of the new
   column on TRAIN and on the old rows.
2. Exactly 13 fits: M1 x 5, M1h x 5, M2 (C2) and M3, M4 (C3). No SELECT row is used.
   All 13 use the one solver mode of `Solver`, fixed in the config.
3. The 14 models answer the same SELECT rows once; `s2_stats` applies the fixed rules.

Everything stays in the output directory, outside Git: rows, models, predictions and
`result.json`. `verify` recomputes what follows from the saved rows and models; it does
not read raw logs and does not refit. Any failure is final. Linux only. The real run is
started by `scripts.s2_launch`, which holds the limits from outside.
"""

import argparse
import importlib
import json
import platform
import re
import shutil
import sys
from collections import Counter
from dataclasses import asdict, dataclass, field
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import _lisjong_native
import lisjong

from adapters.discard_policy import C2, C3
from adapters.games import split_order
from adapters.monzen_gate import GATE_VERSION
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
    _tree_digest,
    load_manifest,
    split_row,
)
from adapters.semantic_features import split_row_v3
from adapters.tanyao_features import COLUMNS_C3, TANYAO_VERSION
from adapters.worker import (
    MAX_POLISH,
    MAX_RISE,
    MIN_CREEP,
    POLISH,
    RESOLUTION,
    TOLERANCE,
    check_fit,
    fit_model,
    polish_record_holds,
)
from scripts import compare_genbutsu as cg
from scripts import compare_semantic as cs
from scripts import diagnose_monzen as dm
from scripts import s2_data as data
from scripts import s2_stats as stats
from scripts.diagnose_ukeire import _git

SCHEMA = "lisjong-learning-s2-teacher-volume-v2"
PREDICTIONS = "predictions.jsonl"
MANIFEST = "source-manifest.json"
ROW_FILES = {"train": "train.rows", "select": "select.rows", "old": "old.rows"}
INDEX = "index.jsonl"
_SHA256 = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class Expected:
    """Identities fixed before the run."""

    arena_revision: str = "a97f894b26c5cca4490e160582c38db501ddc659"
    python: str = "3.14.7"
    riichienv: str = "0.4.12"
    # lisjong #400: the public restricted distance. Same revision for source and native.
    lisjong_revision: str = "35d51986f051a2c8481d9bba4ecf94fd9672ac0c"
    native_extension: str = (
        "3c259dd1d9774b54f3867fcb66047c2d1411aa7d5ae0b5bab79463a964e38cc4"
    )
    lisjong_tree: str = (
        "27844749c3dd6c43eda3b4a32441612076a473e3ee8a40720a5fb040cd758496"
    )
    old_worker: str = "18c483332b925a7e76a714ab293321d73804f9df9acb43e717be834fa44dbeaf"
    # #19: the C2 model fitted on the 1,325 old G rows, and those rows.
    m0_model: str = "fcbd2492d79ed56d190db45332f195cad8723988ae525d3bb9baee819305d142"
    old_g_rows_sha256: str = (
        "85ffcb2da6015ab6ec7b19f8032e2761ca4daf9a599407ca140585d944e731c6"
    )
    old_g_rows_by_game: tuple[int, ...] = (177, 188, 167, 114, 209, 180, 36, 254)
    # #1: its manifest and TRAIN rows. VALIDATION is never opened.
    old_manifest: str = (
        "5a2fa66f001c8c35b033b16ae0358693ffe110b5d0c8f1fef6e3fe690b50be2d"
    )
    old_train_rows: str = (
        "aede8b847346532eac3d40daac3cdfd83cd2f2180108d18db01615c55bbe238a"
    )
    gate_version: str = GATE_VERSION
    feature_version: str = TANYAO_VERSION
    columns: tuple[str, ...] = COLUMNS_C3


@dataclass(frozen=True)
class Limits:
    """`_Meter`, `responses` and `feature_vectors` read their fields by these names."""

    # `scripts.s2_launch` stops the run at 1,500 real seconds; this clock may lag behind.
    max_run_seconds: float = 1450
    max_host_rss_bytes: int = 2 << 30
    score_timeout_seconds: float = 5
    features_timeout_seconds: float = 120
    max_features_output_bytes: int = 64 << 20
    fit_timeout_seconds: float = 120
    fit_cpu_seconds: int = 120
    fit_memory_bytes: int = 1 << 30
    max_output_bytes: int = 4 << 20  # result.json alone
    max_run_bytes: int = 128 << 20
    min_free_disk_bytes: int = 1 << 30
    # The whole service, every process together. Checked from inside.
    cgroup_memory_bytes: int = 2 << 30
    cgroup_swap_bytes: int = 0


@dataclass(frozen=True)
class Solver:
    """The one mode of all 13 fits. The worker has the same values; see src/batch.rs."""

    mode: str = POLISH
    tolerance: float = TOLERANCE
    resolution: float = RESOLUTION
    max_objective_rise: float = MAX_RISE
    max_polish_updates: int = MAX_POLISH
    min_stalled_steps: int = MIN_CREEP


@dataclass(frozen=True)
class Config:
    expected: Expected = field(default_factory=Expected)
    data: data.DataPlan = field(default_factory=data.DataPlan)
    limits: Limits = field(default_factory=Limits)
    solver: Solver = field(default_factory=Solver)
    rule: stats.Rule = field(default_factory=stats.Rule)

    def digest(self) -> str:
        return _json_digest(asdict(self))


CONFIG = Config()
UNVERIFIED = (
    "cross-entropy and teacher agreement are not playing strength",
    "SELECT games are development data analysed before, not an independent evaluation",
    "M0 against M1 mixes teachers, period and positions; it does not rank teachers",
    "intervals cover the choice of SELECT games for fixed fits, not the TRAIN games",
    "the five subsets overlap: their spread is not five independent experiments",
    "the two guards are screening rules on few rows, not proofs of no deterioration",
    "bot versions of the teachers are unknown",
    "the tanyao column is a structural distance, not a yaku or a legal win",
)
VERSIONS = {m: C3 if m in ("m3", "m4") else C2 for m in stats.MODELS}


def own_cgroup(limits: Limits, root: Path = Path("/sys/fs/cgroup")) -> dict:
    """This process must run in a cgroup with exactly the fixed limits."""
    try:
        line = Path("/proc/self/cgroup").read_text().strip()
        group = root / line.removeprefix("0::/")
        memory = (group / "memory.max").read_text().strip()
        swap = (group / "memory.swap.max").read_text().strip()
    except OSError as error:
        raise Stop("the cgroup limits cannot be read") from error
    if (memory, swap) != (
        str(limits.cgroup_memory_bytes),
        str(limits.cgroup_swap_bytes),
    ):
        raise Stop("not inside the fixed memory cgroup")
    return {"path": line, "memory_max": memory, "swap_max": swap}


def cgroup_peak(found: dict | None, root: Path = Path("/sys/fs/cgroup")) -> int | None:
    if found is None:
        return None
    path = root / found["path"].removeprefix("0::/") / "memory.peak"
    return int(path.read_text()) if path.is_file() else None


def check_environment(exp: Expected, materialization) -> dict:
    module = Path(materialization.__file__).resolve()
    arena = Path(_git(module.parent, "rev-parse", "--show-toplevel")).resolve()
    relative = module.relative_to(arena).as_posix()
    if (
        _git(arena, "ls-files", "--", relative) != relative
        or _git(arena, "rev-parse", "HEAD") != exp.arena_revision
        or _git(arena, "status", "--porcelain")
    ):
        raise Stop("Arena checkout is not the clean pinned revision")
    extension = importlib.import_module("_lisjong_native._lisjong_native").__file__
    found = {
        "python": platform.python_version(),
        "riichienv": version("riichienv"),
        "lisjong_revision": _lisjong_native.SOURCE_REVISION,
        "native_extension": _file_digest(extension),
        "lisjong_tree": _tree_digest(lisjong),
        "gate_version": GATE_VERSION,
        "feature_version": TANYAO_VERSION,
        "columns": COLUMNS_C3,
    }
    for name, value in found.items():
        if value != getattr(exp, name):
            raise Stop(f"{name} differs from the pinned one")
    return {"arena_revision": exp.arena_revision, **found, "columns": list(COLUMNS_C3)}


def old_rows(initial: Path, config: Config, materialize, check) -> tuple[list, dict]:
    """#19's G rows with the new column, from the eight TRAIN games of #1 only."""
    exp = config.expected
    _, games = load_manifest((initial / "run/manifest.json").read_bytes(), PLAN)
    train_games = split_order(games)[PLAN.validation_games :]
    rows, discards, counts = [], [], []
    for game in train_games:
        try:
            got, ordinary, record = data.reconstruct(
                game,
                initial / "source/raw" / f"{game.game_id}.jsonl.gz",
                materialize,
                check,
            )
        except data.Unsupported as error:
            raise Stop("an old TRAIN game is no longer reconstructed") from error
        rows += got
        discards += ordinary
        counts.append(record["g_rows"])
    joined = b"".join(data.encoded(rows, C2))
    if (
        sha256(b"".join(discards)).hexdigest() != exp.old_train_rows
        or tuple(counts) != exp.old_g_rows_by_game
        or sha256(joined).hexdigest() != exp.old_g_rows_sha256
    ):
        raise Stop("the old G rows are not those of #19")
    return rows, {
        "games": len(train_games),
        "rows": len(rows),
        "rows_by_game": counts,
        "train_rows_byte_identical": True,
        "c2_rows_sha256": exp.old_g_rows_sha256,
    }


def jobs(subsets: dict) -> list[tuple[str, str, list | None]]:
    """The 13 fits in order: (model, row set, games of the subset)."""
    out = [
        (f"{name}.k{k}", "train", subsets[k][name]["games"])
        for name in ("m1", "m1h")
        for k in subsets
    ]
    return [*out, ("m2", "train", None), ("m3", "train", None), ("m4", "old", None)]


def predict(worker, model: bytes, rows, v3: bool, limits, check):
    """Choices and losses of one model on label-free requests of its own version."""
    requests = [r.request if v3 else split_row_v3(r.c2)[1] for r in rows]
    lines, usage = cg.responses(worker, model, requests, limits, check)
    out = []
    for line, r in zip(lines, rows, strict=True):
        p = cs.predict(line, r)
        top = max(p.scores.values())
        out.append(
            {
                "choice": p.choice,
                "loss": p.loss,
                "kind_loss": p.kind_loss,
                "tie": sum(v == top for v in p.scores.values()) > 1,
            }
        )
    return out, usage


def _vectors(worker, rows, limits) -> list[dict]:
    return dm.feature_vectors(worker, [split_row(r.c1)[1] for r in rows], limits)


def _dependence(worker, rows, limits, rule) -> dict:
    vectors = _vectors(worker, rows, limits)
    return stats.dependence(
        (
            [x + r.columns[a] for a, x in local.items()]
            for r, local in zip(rows, vectors, strict=True)
        ),
        rule,
    )


def _valid_select(records) -> list[str]:
    return [
        r["game_id"] for r in records if r["split"] == data.SELECT and r["supported"]
    ]


def polished(fits: dict) -> list[str]:
    return [name for name, fit in fits.items() if fit["stalled"] != "none"]


def _json(value) -> bytes:
    return json.dumps(value, indent=2, sort_keys=True).encode()


def _lines(values) -> bytes:
    return b"".join(json.dumps(v, sort_keys=True).encode() + b"\n" for v in values)


def identities(
    source: Path,
    initial: Path,
    m0: Path,
    worker,
    old_worker,
    *,
    worker_sha256: str,
    learning_revision: str,
    config: Config,
    materialization,
) -> dict:
    """Every identity that must hold before a run. Writes nothing and opens no raw log."""
    fixed, exp = config == CONFIG, config.expected
    parent = (source / "manifest.json").read_bytes()
    real = sha256(parent).hexdigest() == data.DataPlan().parent_manifest
    if real != fixed:
        raise Stop("the real games need the fixed config, and nothing else uses it")
    if not _SHA256.fullmatch(worker_sha256):
        raise Stop("the new worker's SHA-256 must be fixed in advance")
    code = _provenance(worker, require_clean=fixed)
    if fixed and code["commit"] != learning_revision:
        raise Stop("Learning is not the fixed revision")
    manifest = data.convert_manifest(parent, config.data)
    inputs = {
        "parent_manifest": (source / "manifest.json", config.data.parent_manifest),
        "old_manifest": (initial / "run/manifest.json", exp.old_manifest),
        "old_train_rows": (initial / "run/train.rows", exp.old_train_rows),
        "m0_model": (m0, exp.m0_model),
        "old_worker": (Path(old_worker[0]), exp.old_worker),
        "worker": (Path(worker[0]), worker_sha256),
    }
    for name, (path, digest) in inputs.items():
        if _file_digest(path) != digest:
            raise Stop(f"{name} differs from its fixed identity")
    return {
        "code": code,
        "manifest": manifest,
        "inputs": inputs,
        "environment": check_environment(exp, materialization),
    }


def run(
    source: Path,
    initial: Path,
    m0: Path,
    out: Path,
    worker,
    old_worker,
    *,
    worker_sha256: str,
    learning_revision: str,
    config: Config = CONFIG,
    materialize_game=None,
    check_cgroup: bool = False,
) -> dict:
    """Run once into a new directory. Every stop is final; nothing is retried.

    `check_cgroup` asks for the memory cgroup of the real run with a synthetic config.
    """
    from lisjong_arena.riichilab_source_pilot import materialization

    materialize = materialize_game or materialization.materialize_game
    fixed = config == CONFIG
    limits, rule = config.limits, config.rule
    source, initial, m0, out = (Path(p).resolve() for p in (source, initial, m0, out))
    _check_output(out)
    if shutil.disk_usage(out.parent).free < limits.min_free_disk_bytes:
        raise Stop("free disk below the limit")
    meter = _Meter(limits)
    check = meter.check

    with meter.stage("preflight"):
        cgroup = own_cgroup(limits) if fixed or check_cgroup else None
        found = identities(
            source,
            initial,
            m0,
            worker,
            old_worker,
            worker_sha256=worker_sha256,
            learning_revision=learning_revision,
            config=config,
            materialization=materialization,
        )
        code, manifest, inputs, environment = (
            found[k] for k in ("code", "manifest", "inputs", "environment")
        )
    raw_dir = source / "raw/games"
    out.mkdir()
    result = {
        "schema": SCHEMA,
        "status": "interrupted",
        "stop_reason": None,
        "config": {"fields": asdict(config), "sha256": config.digest()},
        "code": code,
        "identity": {
            **environment,
            **{name: digest for name, (_, digest) in inputs.items()},
        },
        "cgroup": cgroup,
        "unverified": list(UNVERIFIED),
        "old_validation": {"opened": False},
    }
    try:
        _create(out / MANIFEST, _json(manifest))
        model_m0 = m0.read_bytes()

        # ---- rows, floors, subsets: everything before the first fit ----
        with meter.stage("old_rows"):
            old, result["old_rows"] = old_rows(initial, config, materialize, check)
        with meter.stage("m0_reproduction"):
            requests = [split_row_v3(r.c2)[1] for r in old]
            answers = [
                cg.responses(w, model_m0, requests, limits, check)[0]
                for w in (old_worker, worker)
            ]
            if answers[0] != answers[1]:
                raise Stop("the new worker answers M0 differently")
            result["m0_reproduction"] = {"rows": len(requests), "identical": True}
        with meter.stage("reconstruct"):
            rows, records = data.collect(
                manifest, raw_dir, materialize, config.data, check
            )
        train, select = rows[data.TRAIN], rows[data.SELECT]
        if {r.game_id for r in train} & {r.game_id for r in select}:
            raise Stop("a game is on both sides of the split")
        result["games"] = records
        result["missingness"] = data.missingness(records, config.data)
        result["support"] = data.support(rows, config.data)
        subsets = data.subsets(records, config.data)
        result["subsets"] = subsets
        sets = {"train": train, "select": select, "old": old}
        for name, file in ROW_FILES.items():
            _create(out / file, b"".join(r.row for r in sets[name]))
        _create(
            out / INDEX,
            _lines({"set": n, **r.index()} for n in ROW_FILES for r in sets[n]),
        )
        with meter.stage("dependence"):
            result["dependence"] = {
                name: _dependence(worker, sets[name], limits, rule)
                for name in ("train", "old")
            }
            if not all(d["independent"] for d in result["dependence"].values()):
                raise Stop("the tanyao column is a linear function of the others")

        # ---- exactly 13 fits, none of them on a SELECT row ----
        models, fits = {"m0": model_m0}, {}
        result["fits"] = fits  # a stop keeps the records of the fits before it
        _create(out / "model.m0.txt", model_m0)
        with meter.stage("fit"):
            for name, source_set, games in jobs(subsets):
                check()
                result["fit_in_progress"] = name
                chosen = data.fit_rows(sets[source_set], games)
                encoded = data.encoded(chosen, VERSIONS[name])
                record, usage = {}, {}
                models[name] = fit_model(
                    worker,
                    encoded,
                    out / f"model.{name}.txt",
                    timeout=limits.fit_timeout_seconds,
                    cpu_seconds=limits.fit_cpu_seconds,
                    memory_bytes=limits.fit_memory_bytes,
                    usage=usage,
                    version=VERSIONS[name],
                    stats=record,
                    solver=config.solver.mode,
                )
                fits[name] = {
                    **data.composition(chosen, config.data),
                    "rows_sha256": sha256(b"".join(encoded)).hexdigest(),
                    "model_sha256": sha256(models[name]).hexdigest(),
                    "weights": [float(v) for v in models[name].split()[1:]],
                    **record,
                    "usage": usage,
                }
        if tuple(models) != stats.MODELS or len(fits) != 13:
            raise Stop("not exactly the planned fits")
        del result["fit_in_progress"]
        result["polished_fits"] = polished(fits)

        # ---- one reading of SELECT ----
        with meter.stage("score"):
            preds = {}
            for name in stats.MODELS:
                preds[name], meter.worker[f"score_{name}"] = predict(
                    worker, models[name], select, VERSIONS[name] is C3, limits, check
                )
            _create(
                out / PREDICTIONS,
                _lines(
                    {m: preds[m][i] for m in stats.MODELS} for i in range(len(select))
                ),
            )
            vectors = _vectors(worker, select, limits)
        with meter.stage("statistics"):
            result["select"] = stats.analyse(
                select,
                _valid_select(records),
                preds,
                vectors,
                dict(config.data.teachers),
                rule,
            )
        with meter.stage("inputs_after"):
            for name, (path, digest) in inputs.items():
                if _file_digest(path) != digest:
                    raise Stop(f"{name} changed during the run")
            for g in manifest["games"]:
                path = raw_dir / f"{g['game_id']}.jsonl.gz"
                if _file_digest(path) != g["content_sha256"]:
                    raise Stop("a raw log changed during the run")
            result["inputs_unchanged"] = True
        # The limit holds for the whole directory, so leave room for `result.json`.
        if cg._run_bytes(out) + limits.max_output_bytes > limits.max_run_bytes:
            raise Stop("output directory exceeds the disk limit")
        result["status"] = "completed"
    except Exception as error:  # any failure is final
        result["status"] = "stopped"
        result["stop_reason"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        result["resources"] = {**meter.report(out), "cgroup_peak": cgroup_peak(cgroup)}
        result["files"] = {
            p.name: cg._artifact(out, p.name)
            for p in sorted(out.iterdir())
            if p.is_file()
        }
        encoded = _json(result)
        if len(encoded) > limits.max_output_bytes:
            result = {k: result[k] for k in ("schema", "config", "resources")} | {
                "status": "stopped",
                "stop_reason": "Stop: output too large",
            }
            encoded = _json(result)
        _create(out / "result.json", encoded)
    if result["status"] != "completed":
        raise Stop(result["stop_reason"])
    return result


def verify(
    out: Path, worker, config: Config = CONFIG, *, learning_revision: str | None = None
) -> dict:
    """Recompute what follows from the saved rows and models, against the fixed config.

    Every saved fit is evaluated once more on its rows: objective and largest gradient
    must be the recorded ones. Not covered, because only the run itself saw it: the raw
    logs behind the rows, the recorded reasons of excluded games, the path of each descent
    and the resources.
    """
    out = Path(out).resolve()
    result = json.loads((out / "result.json").read_bytes(), object_pairs_hook=_strict)

    def need(condition, what):
        if not condition:
            raise ValueError(f"verify: {what} differs")

    need(
        (result["schema"], result["status"]) == (SCHEMA, "completed"),
        "schema or status",
    )
    need(
        result["config"]
        == {"fields": json.loads(_json(asdict(config))), "sha256": config.digest()},
        "config",
    )
    exp, identity = config.expected, result["identity"]
    need(_file_digest(worker[0]) == identity["worker"], "worker")
    need(identity["parent_manifest"] == config.data.parent_manifest, "parent manifest")
    for name in set(identity) - {"worker", "parent_manifest"}:
        need(identity[name] == json.loads(_json(getattr(exp, name))), name)
    if config == CONFIG:
        need(result["code"]["clean"] is True, "clean tree")
        peak = result["resources"]["cgroup_peak"]
        need(
            type(peak) is int and 0 < peak <= config.limits.cgroup_memory_bytes, "peak"
        )
    need(cg._run_bytes(out) <= config.limits.max_run_bytes, "output size")
    if learning_revision is not None:
        need(result["code"]["commit"] == learning_revision, "Learning revision")
    names = {p.name for p in out.iterdir()} - {"result.json"}
    need(names == set(result["files"]), "file set")
    for name, recorded in result["files"].items():
        need(cg._artifact(out, name) == recorded, name)
    limits, plan, rule = config.limits, config.data, config.rule

    manifest = json.loads((out / MANIFEST).read_bytes(), object_pairs_hook=_strict)
    ids = [g["game_id"] for g in manifest["games"]]
    train_ids, select_ids = data.split_ids(ids, plan)
    need(ids == train_ids + select_ids, "game order")
    need(manifest["parent"]["sha256"] == plan.parent_manifest, "manifest parent")
    need(
        [g["split"] for g in manifest["games"]]
        == [data.TRAIN] * len(train_ids) + [data.SELECT] * len(select_ids),
        "manifest split",
    )
    seats = {(g["game_id"], s, b) for g in manifest["games"] for s, b in g["teachers"]}
    need(
        Counter(b for _, _, b in seats)
        == dict.fromkeys(dict(plan.teachers), plan.seats_per_teacher),
        "teacher seats",
    )
    need(
        (data.id_digest(train_ids), data.id_digest(select_ids))
        == (plan.train_digest, plan.select_digest),
        "split",
    )
    index = [json.loads(line) for line in (out / INDEX).read_bytes().splitlines()]
    sets = {}
    for name, file in ROW_FILES.items():
        entries = [e for e in index if e["set"] == name]
        lines = (out / file).read_bytes().splitlines(keepends=True)
        need(len(entries) == len(lines), f"{name} rows")
        sets[name] = [
            data.GRow(e["game_id"], e["seat"], e["bot"], e["ordinal"], line)
            for e, line in zip(entries, lines, strict=True)
        ]
    need({r.game_id for r in sets["train"]} <= set(train_ids), "TRAIN games")
    need({r.game_id for r in sets["select"]} <= set(select_ids), "SELECT games")
    for name in ("train", "select"):
        need({(r.game_id, r.seat, r.bot) for r in sets[name]} <= seats, "row seats")
    old = sha256(b"".join(data.encoded(sets["old"], C2))).hexdigest()
    need(old == exp.old_g_rows_sha256, "old G rows")
    records = result["games"]
    keys = ("game_id", "split", "teachers", "ended_at")
    need(
        [[r[k] for k in keys] for r in records]
        == [[g[k] for k in keys] for g in manifest["games"]],
        "game records",
    )
    need(data.missingness(records, plan) == result["missingness"], "missingness")
    for r in records:
        got = sum(g.game_id == r["game_id"] for g in sets[r["split"]])
        need(got == r["g_rows"], "G rows of a game")
    need(
        data.support({k: sets[k] for k in ("train", "select")}, plan)
        == result["support"],
        "support",
    )
    subsets = data.subsets(records, plan)
    need(subsets == result["subsets"], "subsets")
    need(
        {n: _dependence(worker, sets[n], limits, rule) for n in ("train", "old")}
        == result["dependence"],
        "dependence",
    )
    planned = jobs(subsets)
    need({n for n, _, _ in planned} == set(result["fits"]), "fits")
    for name, source_set, games in planned:
        chosen = data.fit_rows(sets[source_set], games)
        encoded = data.encoded(chosen, VERSIONS[name])
        fit = result["fits"][name]
        for key, value in data.composition(chosen, plan).items():
            need(fit[key] == value, f"fit {key}")
        need(0 <= fit["max_gradient"] <= config.solver.tolerance, "fit convergence")
        need(polish_record_holds(fit), "fit solver record")
        model = (out / f"model.{name}.txt").read_bytes()
        need(fit["weights"] == [float(v) for v in model.split()[1:]], "fit weights")
        need(sha256(b"".join(encoded)).hexdigest() == fit["rows_sha256"], "fit rows")
        need(
            _file_digest(out / f"model.{name}.txt") == fit["model_sha256"], "fit model"
        )
        again = check_fit(
            worker,
            out / f"model.{name}.txt",
            encoded,
            timeout=limits.fit_timeout_seconds,
        )
        need(again == {k: fit[k] for k in again}, "fit stationarity")
    need(result["polished_fits"] == polished(result["fits"]), "polished fits")
    need(_file_digest(out / "model.m0.txt") == config.expected.m0_model, "M0")
    preds = {}
    for name in stats.MODELS:
        model = (out / f"model.{name}.txt").read_bytes()
        preds[name], _ = predict(
            worker, model, sets["select"], VERSIONS[name] is C3, limits, lambda: None
        )
    saved = (out / PREDICTIONS).read_bytes()
    again = _lines(
        {m: preds[m][i] for m in stats.MODELS} for i in range(len(sets["select"]))
    )
    need(saved == again, "predictions")
    analysis = stats.analyse(
        sets["select"],
        _valid_select(records),
        preds,
        _vectors(worker, sets["select"], limits),
        dict(plan.teachers),
        rule,
    )
    need(json.loads(_json(analysis)) == result["select"], "statistics or judgment")
    return {
        "verified": True,
        "result_sha256": _file_digest(out / "result.json"),
        "refitted": False,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("run")
    c = commands.add_parser("check", help="the identities of a run; starts nothing")
    for command in (p, c):
        for name in ("source", "initial", "m0"):
            command.add_argument(name, type=Path)
        for name in ("worker-sha256", "old-worker"):
            command.add_argument(f"--{name}", required=True)
    p.add_argument("out", type=Path)
    v = commands.add_parser("verify")
    v.add_argument("out", type=Path)
    for command in (p, c, v):
        for name in ("worker", "learning-revision", "config-sha256"):
            command.add_argument(f"--{name}", required=True)
    args = parser.parse_args(argv)
    if args.config_sha256 != CONFIG.digest():
        raise Stop("the config is not the one fixed for the run")
    if args.command == "verify":
        checked = verify(
            args.out, (args.worker,), learning_revision=args.learning_revision
        )
        print(json.dumps(checked, sort_keys=True))
        return 0
    if args.command == "check":
        from lisjong_arena.riichilab_source_pilot import materialization

        found = identities(
            args.source,
            args.initial,
            args.m0,
            (args.worker,),
            (args.old_worker,),
            worker_sha256=args.worker_sha256,
            learning_revision=args.learning_revision,
            config=CONFIG,
            materialization=materialization,
        )
        print(json.dumps({"checked": True, "games": len(found["manifest"]["games"])}))
        return 0
    result = run(
        args.source,
        args.initial,
        args.m0,
        args.out,
        (args.worker,),
        (args.old_worker,),
        worker_sha256=args.worker_sha256,
        learning_revision=args.learning_revision,
    )
    print(json.dumps(result["select"]["judgment"], indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
