"""Initial discard-v1 run: fixed plan, game manifest, split, one-pass fit, metrics, verify.

Real data enters only through `run()` from an approved host that supplies `replay`
(see docs/initial-run.md). The CLI runs the synthetic rehearsal and `verify`.
POSIX only: CPU, memory and limits use the `resource` module.
"""

import argparse
import json
import math
import platform
import re
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path

import lisjong.action_vocabulary
import lisjong.policy_contract
from lisjong.policy_contract import Seat

from . import synthetic
from .discard_policy import parse_scores
from .games import Game, prepare_games, split_order
from .worker import ScoreProcess, WorkerError, fit_model

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_SCHEMA = "lisjong-learning-game-manifest-v1"
DATED_MANIFEST_SCHEMA = "lisjong-learning-game-manifest-v2"
RUN_SCHEMA = "lisjong-learning-discard-run-v1"
NEW_LICENSE_CUTOFF = "2026-12-13T00:00:00Z"  # Project #86: game end time, UTC
RIICHILAB_SOURCE = {
    "provider": "RiichiLab",
    "url": "https://riichi.dev/",
    "license": "CC-BY-4.0",
    "license_url": "https://creativecommons.org/licenses/by/4.0/",
}
_SYNTHETIC_SOURCE = {
    **dict.fromkeys((*RIICHILAB_SOURCE, "attribution", "changes"), "none"),
    "provider": "synthetic-fixture",
}
FILES = ("manifest.json", "train.rows", "validation.rows", "model.txt")
_TIME = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z")
_END_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_END_MINUTE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}Z")
_GAME_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}")
_REVISION = re.compile(r"[0-9a-f]{40}")
_SHA256 = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class Plan:
    """Protocol invariants of the initial run. Changing any field is a new plan."""

    name: str = "discard-v1-initial-10"
    games: int = 10
    validation_games: int = 2
    epochs: int = 1  # the v1 worker makes exactly one pass in input order
    game_mode: str = "4p-red-half"
    teacher_seats: int = 4  # every seat's reconstructable ordinary discard
    max_rows_per_split: int = 20_000
    max_run_seconds: float = 1800
    fit_timeout_seconds: float = 60
    fit_cpu_seconds: int = 60
    fit_memory_bytes: int = 1 << 30
    score_timeout_seconds: float = 5
    max_host_rss_bytes: int = 4 << 30
    min_free_disk_bytes: int = 1 << 30
    max_run_bytes: int = 64 << 20

    def digest(self) -> str:
        return _json_digest(asdict(self))


PLAN = Plan()


class Stop(RuntimeError):
    """A fixed limit or stop condition. Nothing is retried, topped up or re-split."""


def _json_digest(value) -> str:
    return sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _file_digest(path: Path) -> str:
    return sha256(Path(path).read_bytes()).hexdigest()


def _tree_digest(package) -> str:
    base = Path(package.__file__).parent
    h = sha256()
    for path in sorted(base.rglob("*.py")):
        h.update(path.relative_to(base).as_posix().encode() + b"\0")
        h.update(path.read_bytes() + b"\0")
    return h.hexdigest()


def _strict(pairs):
    keys = [k for k, _ in pairs]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate JSON key")
    return dict(pairs)


def _exact(value, keys, what: str) -> dict:
    if type(value) is not dict or set(value) != set(keys):
        raise ValueError(f"unexpected {what} fields")
    return value


def _text(value, limit=512) -> str:
    if type(value) is not str or not value or len(value) > limit or not value.isascii():
        raise ValueError("expected a non-empty ASCII string")
    return value


def _time(value) -> datetime:
    if type(value) is not str or not _TIME.fullmatch(value):
        raise ValueError("timestamps must be YYYY-MM-DDTHH:MM:SSZ")
    return datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC)


def _end_lower_bound(value, game_id: str, evidence_url) -> datetime:
    """Check declared UTC precision and the official end-date path.

    This is an interval's lower bound for ordering checks, not an inferred
    end time. The host must establish the evidence against the actual download.
    """
    if type(value) is str and _END_DATE.fullmatch(value):
        lower = datetime.strptime(value, "%Y-%m-%d").replace(tzinfo=UTC)
    elif type(value) is str and _END_MINUTE.fullmatch(value):
        lower = datetime.strptime(value, "%Y-%m-%dT%H:%MZ").replace(tzinfo=UTC)
    else:
        lower = _time(value)
    expected = (
        f"https://logs.riichi.dev/mjai-logs/{lower:%Y/%m/%d}/{game_id}.jsonl.gz"
    )
    if type(evidence_url) is not str or evidence_url != expected:
        raise ValueError("end-date evidence URL differs from the UTC date or game ID")
    return lower


def load_manifest(
    data: bytes, plan: Plan = PLAN, *, now: datetime | None = None
) -> tuple[str, tuple[Game, ...]]:
    """Validate the host's game manifest. Unknown fields, kinds or versions fail closed."""
    now = now or datetime.now(UTC)
    if len(data) > 1 << 20:
        raise ValueError("manifest too large")
    m = _exact(
        json.loads(data, object_pairs_hook=_strict),
        ("schema", "data_kind", "source", "replay", "games"),
        "manifest",
    )
    schema = m["schema"]
    if schema not in (MANIFEST_SCHEMA, DATED_MANIFEST_SCHEMA):
        raise ValueError("unknown manifest schema")
    kind = m["data_kind"]
    dated = schema == DATED_MANIFEST_SCHEMA
    if dated and kind != "riichilab":
        raise ValueError("dated manifest is only for RiichiLab")
    source = _exact(
        m["source"], (*RIICHILAB_SOURCE, "attribution", "changes"), "source"
    )
    replay = _exact(
        m["replay"], ("riichienv", "arena_revision", "lisjong_revision"), "replay"
    )
    if kind == "riichilab":
        if any(source[k] != v for k, v in RIICHILAB_SOURCE.items()):
            raise ValueError("source is not the CC BY 4.0 RiichiLab release")
        for key in ("attribution", "changes"):
            _text(source[key])
        _text(replay["riichienv"], 32)
        if not all(
            type(replay[k]) is str and _REVISION.fullmatch(replay[k])
            for k in ("arena_revision", "lisjong_revision")
        ):
            raise ValueError("replay revisions must be full commit IDs")
    elif kind == "synthetic":
        if source != _SYNTHETIC_SOURCE or set(replay.values()) != {"none"}:
            raise ValueError("synthetic manifests name no real source or replay")
    else:
        raise ValueError("unknown data kind")
    entries = m["games"]
    if type(entries) is not list or len(entries) != plan.games:
        raise Stop("game count differs from the plan; never topped up")
    cutoff, games = _time(NEW_LICENSE_CUTOFF), []
    for e in entries:
        _exact(
            e,
            (
                "game_id",
                "content_sha256",
                "ended_at",
                "acquired_at",
                "source_ref",
                "game_mode",
                "teachers",
                *(("end_date_source",) if dated else ()),
            ),
            "game",
        )
        if type(e["game_id"]) is not str or not _GAME_ID.fullmatch(e["game_id"]):
            raise ValueError("unsupported game ID format")
        if type(e["content_sha256"]) is not str or not _SHA256.fullmatch(
            e["content_sha256"]
        ):
            raise ValueError("content digest must be lowercase SHA-256 hex")
        ended = (
            _end_lower_bound(e["ended_at"], e["game_id"], e["end_date_source"])
            if dated
            else _time(e["ended_at"])
        )
        acquired = _time(e["acquired_at"])
        if kind == "riichilab" and not cutoff <= ended <= acquired <= now:
            raise ValueError("game end and acquisition times are out of order")
        _text(e["source_ref"])
        if e["game_mode"] != plan.game_mode:
            raise ValueError("game mode differs from the plan")
        teachers = e["teachers"]
        if (
            type(teachers) is not list
            or len(teachers) != plan.teacher_seats
            or any(
                type(t) is not list
                or len(t) != 2
                or any(type(v) is not int for v in t)
                or t[1] < 0
                for t in teachers
            )
            or sorted(t[0] for t in teachers) != list(range(4))
        ):
            raise ValueError("teachers must map every seat to one bot ID")
        games.append(
            Game(
                e["game_id"],
                e["content_sha256"],
                tuple((Seat(s), bot) for s, bot in sorted(teachers)),
            )
        )
    games = tuple(games)
    if kind == "synthetic" and games != synthetic.games(plan.games):
        raise ValueError("the synthetic label is only for the built-in fixture")
    return kind, games


def require_content(game: Game, raw: bytes) -> bytes:
    """For the host's replay: the exact bytes named in the manifest, before parsing."""
    if sha256(raw).hexdigest() != game.content_sha256:
        raise ValueError("raw game content differs from the manifest digest")
    return raw


def _rss(value: int) -> int:
    return value if sys.platform == "darwin" else value * 1024


def _cpu(usage) -> float:
    return usage.ru_utime + usage.ru_stime


class _Meter:
    def __init__(self, plan: Plan):
        self.plan = plan
        self.deadline = time.monotonic() + plan.max_run_seconds
        self.stages = {}
        self.worker = {}  # each worker process's own CPU seconds and peak RSS

    def check(self) -> None:
        if time.monotonic() > self.deadline:
            raise Stop("run wall-time limit exceeded")
        peak = _rss(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        if peak > self.plan.max_host_rss_bytes:
            raise Stop("host memory limit exceeded")

    @contextmanager
    def stage(self, name: str):
        wall = time.perf_counter()
        own = resource.getrusage(resource.RUSAGE_SELF)
        kids = resource.getrusage(resource.RUSAGE_CHILDREN)
        try:
            yield
        finally:
            own2 = resource.getrusage(resource.RUSAGE_SELF)
            kids2 = resource.getrusage(resource.RUSAGE_CHILDREN)
            self.stages[name] = {
                "wall_seconds": time.perf_counter() - wall,
                "host_cpu_seconds": _cpu(own2) - _cpu(own),
                "child_cpu_seconds": _cpu(kids2) - _cpu(kids),
            }
        self.check()

    def report(self, out: Path) -> dict:
        return {
            "stages": self.stages,
            "host_peak_rss_bytes": _rss(
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            ),
            # Largest of every reaped child (git, rustc and workers): not the worker alone.
            "reaped_children_peak_rss_bytes": _rss(
                resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
            ),
            "worker": self.worker,
            "run_dir_bytes": sum(p.stat().st_size for p in out.iterdir()),
        }


def _provenance(worker, require_clean: bool) -> dict:
    def git(*args):
        return subprocess.run(
            ["git", "-C", str(ROOT), *args], capture_output=True, check=True, text=True
        ).stdout.strip()

    dirty = bool(git("status", "--porcelain"))
    if require_clean and dirty:
        raise Stop("source tree has uncommitted changes")
    rustc = shutil.which("rustc")
    return {
        "commit": git("rev-parse", "HEAD"),
        "clean": not dirty,
        "worker_sha256": _file_digest(worker[0]),
        "adapters_sha256": {
            p.name: _file_digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))
        },
        "lisjong_policy_contract_tree": _tree_digest(lisjong.policy_contract),
        "lisjong_action_vocabulary_tree": _tree_digest(lisjong.action_vocabulary),
        "rustc": subprocess.run(
            [rustc, "-V"], capture_output=True, text=True, check=True
        ).stdout.strip()
        if rustc
        else None,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "libc": "-".join(platform.libc_ver()),
    }


def _check_output(out: Path) -> None:
    if out.exists() or not out.parent.is_dir():
        raise ValueError("output must be a new directory under an existing parent")
    if any((p / ".git").exists() for p in (out, *out.parents)):
        raise ValueError("run output must stay outside every Git work tree")


def _create(path: Path, data: bytes) -> None:
    with open(path, "xb") as f:
        f.write(data)


def split_row(row: bytes) -> tuple[int, bytes, list[int]]:
    """Teacher label, the label-free request, and its legal action IDs."""
    head, label, request = row.split(b" ", 2)
    fields = request.split()
    if head != b"T1" or not request.endswith(b"\n") or fields[:1] != [b"D1"]:
        raise ValueError("not a training row")
    if len(fields) != 4:
        raise ValueError("not a training row")
    legal = [int(v) for v in fields[3].split(b",")]
    if int(label) not in legal:
        raise ValueError("teacher outside the legal set")
    return int(label), request, legal


def evaluate(
    worker, model: bytes, splits: dict, plan: Plan, check=lambda: None, usage=None
) -> dict:
    """Score each row once through the real worker. Labels stay on the host."""
    metrics = {}
    proc = ScoreProcess(worker, timeout=plan.score_timeout_seconds)
    with proc:
        proc.write(model)
        proc.flush()
        if proc.readline(16) != b"READY1\n":
            raise WorkerError("worker did not accept the model")
        for name, rows in splits.items():
            losses, uniform, hits = [], [], 0
            for row in rows:
                check()
                label, request, legal = split_row(row)
                proc.write(request)
                proc.flush()
                best, scores = parse_scores(proc.readline(8192), legal)
                top = max(scores.values())
                lse = top + math.log(
                    math.fsum(math.exp(v - top) for v in scores.values())
                )
                losses.append(lse - scores[label])
                uniform.append(math.log(len(scores)))
                hits += best == label
            n = len(rows)
            metrics[name] = {
                "rows": n,
                "loss": math.fsum(losses) / n,  # mean softmax cross-entropy, nats
                "accuracy": hits / n,  # imitation agreement; not strength
                "uniform_loss": math.fsum(uniform) / n,  # reference: equal logits
            }
    if usage is not None:
        usage.update(proc.usage or {})
    return metrics


def run(
    manifest: bytes,
    replay,
    out: Path,
    worker,
    *,
    plan: Plan = PLAN,
    require_clean: bool = True,
    now: datetime | None = None,
) -> dict:
    """Execute the fixed plan once into a new directory. Any stop is final for this run."""
    if plan.epochs != 1:
        raise ValueError("the v1 worker trains exactly one pass")
    kind, games = load_manifest(manifest, plan, now=now)
    if kind != "synthetic" and (plan != PLAN or not require_clean):
        raise ValueError("real data runs use the fixed plan and a clean source tree")
    out = Path(out).resolve()
    _check_output(out)
    free = shutil.disk_usage(out.parent).free
    if free < plan.min_free_disk_bytes:
        raise Stop("free disk below the plan minimum")
    meter = _Meter(plan)
    with meter.stage("preflight"):
        code = _provenance(worker, require_clean)
    out.mkdir()
    record = {
        "schema": RUN_SCHEMA,
        "status": "interrupted",
        "stop_reason": None,
        "data_kind": kind,
        "plan": {"fields": asdict(plan), "sha256": plan.digest()},
        "code": code,
        "free_disk_bytes_at_start": free,
        "split": {"rule": "discard-split-v1", "order": "split key, then observation"},
    }
    try:
        _create(out / "manifest.json", manifest)

        def guarded(game, observe):
            meter.check()
            return replay(game, observe)

        with meter.stage("replay"):
            part = prepare_games(games, plan.validation_games, guarded)
        record["games"] = [
            {
                "game_id": s.game.game_id,
                "content_sha256": s.game.content_sha256,
                "split": s.split,
                "decisions": s.decisions,
                "forced": s.forced,
                "model_rows": s.model_rows,
                "unresolved": [list(u) for u in s.unresolved],
            }
            for s in part.summaries
        ]
        splits = {
            "train": [e.row for e in part.train],
            "validation": [e.row for e in part.validation],
        }
        if max(map(len, splits.values())) > plan.max_rows_per_split:
            raise Stop("teacher rows exceed the plan limit")
        for name, rows in splits.items():
            _create(out / f"{name}.rows", b"".join(rows))
        with meter.stage("fit"):
            meter.worker["fit"] = {}
            model = fit_model(
                worker,
                splits["train"],
                out / "model.txt",
                timeout=plan.fit_timeout_seconds,
                cpu_seconds=plan.fit_cpu_seconds,
                memory_bytes=plan.fit_memory_bytes,
                usage=meter.worker["fit"],
            )
        with meter.stage("evaluate"):
            meter.worker["evaluate"] = {}
            record["metrics"] = evaluate(
                worker, model, splits, plan, meter.check, meter.worker["evaluate"]
            )
        if sum(p.stat().st_size for p in out.iterdir()) > plan.max_run_bytes:
            raise Stop("run directory exceeds the disk limit")
        record["status"] = "completed"
    except Exception as error:  # any failure stops the run; only BaseException is left
        record["status"] = "stopped"
        record["stop_reason"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        record["resources"] = meter.report(out)
        record["files"] = {
            name: {
                "sha256": _file_digest(out / name),
                "bytes": (out / name).stat().st_size,
            }
            for name in FILES
            if (out / name).is_file()
        }
        _create(out / "run.json", json.dumps(record, indent=2, sort_keys=True).encode())
    return record


def verify(run_dir: Path, worker) -> dict:
    """Same files, same worker binary: refit and rescore must reproduce the record exactly."""
    run_dir = Path(run_dir)
    record = json.loads((run_dir / "run.json").read_bytes(), object_pairs_hook=_strict)
    if record.get("schema") != RUN_SCHEMA or record.get("status") != "completed":
        raise ValueError("not a completed run record")
    plan = Plan(**record["plan"]["fields"])
    if plan.digest() != record["plan"]["sha256"]:
        raise ValueError("plan digest mismatch")
    if record["data_kind"] != "synthetic" and plan != PLAN:
        raise ValueError("real data runs must use the fixed plan")
    for name in FILES:
        if _file_digest(run_dir / name) != record["files"][name]["sha256"]:
            raise ValueError(f"{name} differs from the record")
    if _file_digest(worker[0]) != record["code"]["worker_sha256"]:
        raise ValueError("worker binary differs from the recorded one")
    kind, games = load_manifest((run_dir / "manifest.json").read_bytes(), plan)
    expected = [
        (g.game_id, "validation" if i < plan.validation_games else "train")
        for i, g in enumerate(split_order(games))
    ]
    if kind != record["data_kind"] or expected != [
        (g["game_id"], g["split"]) for g in record["games"]
    ]:
        raise ValueError("data kind or game split differs from the manifest")
    splits = {
        name: (run_dir / f"{name}.rows").read_bytes().splitlines(keepends=True)
        for name in ("train", "validation")
    }
    with tempfile.TemporaryDirectory() as tmp:
        model = fit_model(
            worker,
            splits["train"],
            Path(tmp, "model"),
            timeout=plan.fit_timeout_seconds,
            cpu_seconds=plan.fit_cpu_seconds,
            memory_bytes=plan.fit_memory_bytes,
        )
    if model != (run_dir / "model.txt").read_bytes():
        raise ValueError("refit model differs")
    if evaluate(worker, model, splits, plan) != record["metrics"]:
        raise ValueError("metrics differ")
    return {"verified": True, "model_sha256": sha256(model).hexdigest()}


def synthetic_manifest(plan: Plan = PLAN) -> bytes:
    source = _SYNTHETIC_SOURCE
    return json.dumps(
        {
            "schema": MANIFEST_SCHEMA,
            "data_kind": "synthetic",
            "source": source,
            "replay": dict.fromkeys(
                ("riichienv", "arena_revision", "lisjong_revision"), "none"
            ),
            "games": [
                {
                    "game_id": g.game_id,
                    "content_sha256": g.content_sha256,
                    "ended_at": NEW_LICENSE_CUTOFF,
                    "acquired_at": NEW_LICENSE_CUTOFF,
                    "source_ref": "synthetic",
                    "game_mode": plan.game_mode,
                    "teachers": [[int(s), bot] for s, bot in g.teachers],
                }
                for g in synthetic.games(plan.games)
            ],
        },
        indent=2,
    ).encode()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m adapters.run")
    parser.add_argument("command", choices=("rehearse", "verify"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--worker", type=Path, required=True)
    args = parser.parse_args(argv)
    worker = (str(args.worker.resolve()),)
    if args.command == "rehearse":
        record = run(
            synthetic_manifest(),
            synthetic.replay,
            args.directory,
            worker,
            require_clean=False,
        )
        summary = {k: record[k] for k in ("status", "data_kind", "metrics")}
    else:
        summary = verify(args.directory, worker)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
