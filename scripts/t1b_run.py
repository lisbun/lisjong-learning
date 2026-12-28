"""lisjong-project #155 T1 stage B: the steps of the one run (ticket v2, section 7).

    python -B -m scripts.t1b_run STEP SOURCE S2_RESULT T0_RECORDS BOT WORKER OUT <pins>

STEP is one of `check`, `restore`, `ask-first`, `ask-rest`, `learn`, `select`, `verify`,
in this order; `scripts.t1b_launch` starts them and watches time and memory. A step
writes its record last and never runs twice. Every failure is final. SELECT is opened by
`select` alone, after `learn` froze every model. `seat` is not one of them: it asks one
TRAIN seat before the run, into an output of its own. See docs/t1b-teacher-b.md.
"""

import argparse
import gzip
import json
import multiprocessing
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import _lisjong_native
import lisjong_arena
from lisjong_arena.miai_teacher.__main__ import read_bot
from lisjong_arena.miai_teacher.log_answers import analyzing
from lisjong_arena.miai_teacher.sandbox import SandboxedBot, own_scope, teacher_units
from lisjong_arena.policy_catalog import create_placement_aware_speed_call

from adapters import miai_inputs as inputs
from adapters.run import ROOT, Stop, _file_digest, _json_digest
from scripts import s2_data
from scripts import t0_restore as t0
from scripts import t1b_data as td
from scripts import t1b_fit as fit
from scripts import t1b_plan as tp
from scripts import t1b_scope as ts
from scripts import t1b_stats as stats
from scripts.compare_s2 import cgroup_peak, own_cgroup
from scripts.diagnose_ukeire import _git

STEPS = ("check", "restore", "ask-first", "ask-rest", "learn", "select", "verify")
SEAT = "seat"
SCHEMA = "lisjong-learning-t1b-v2"
PYTHON, TORCH, RIICHIENV = "3.14.7", "2.13.0+cpu", "0.4.12"
FROZEN, OPENED = "frozen.json", "select-opened.json"
KANS = frozenset({"ankan", "kakan", "daiminkan"})


@dataclass(frozen=True)
class Pins:
    learning: str
    arena: str
    lisjong: str
    bot: str
    worker: str


@dataclass(frozen=True)
class Run:
    source: Path
    s2_result: Path
    t0_records: Path
    bot: Path
    worker: Path
    out: Path
    pins: Pins
    # What `learn` froze, as the launcher kept it. Only `select` and `verify` need it.
    frozen: str | None = None
    config: td.Config = td.CONFIG
    # The fixture's teacher: a function that takes a script. None is the real sandbox.
    launch: object = None
    confined: bool = True
    # The file that names the seat of `seat`, and its SHA-256.
    target: Path | None = None
    target_pin: str = tp.SEAT_TARGET

    @property
    def answers(self) -> Path:
        return self.out / "answers"

    def tables(self, split=s2_data.TRAIN) -> list[t0.Table]:
        parent = (self.source / "manifest.json").read_bytes()
        return t0.tables(parent, self.config.data, split)

    def raws(self, tables) -> t0.Raws:
        return t0.Raws(self.source / "raw/games", tables)

    def teacher(self):
        return analyzing(read_bot(str(self.bot)))

    def record(self, step: str) -> dict:
        return td.load_json(self.out / f"step-{step}.json")


def pool(run: Run, function, items):
    """Results in order, from a fixed number of fresh processes. An error is final."""
    context = multiprocessing.get_context("spawn")
    workers = run.config.limits.workers
    with ProcessPoolExecutor(workers, mp_context=context, initializer=_child) as jobs:
        try:
            yield from jobs.map(function, items)
        except BaseException:
            jobs.shutdown(cancel_futures=True)
            raise


def _child() -> None:
    forbid_network()
    fit.one_thread()


def forbid_network() -> None:
    """Nothing here needs a network; Python code that tries to use one stops."""

    def refuse(event, args):
        unix = event == "socket.connect" and isinstance(args[1], (str, bytes))
        if event in ("socket.connect", "socket.getaddrinfo") and not unix:
            raise Stop("this run has no network")

    sys.addaudithook(refuse)


# -- before anything is read -----------------------------------------------------------


def identities(run: Run) -> dict:
    """Everything fixed in advance. Opens no raw log."""
    parent = (run.source / "manifest.json").read_bytes()
    real = sha256(parent).hexdigest() == s2_data.DataPlan().parent_manifest
    if real != (run.config == td.CONFIG) or (real and run.launch is not None):
        raise Stop("the real games need the fixed config, and nothing else uses it")
    if real and not run.confined:
        raise Stop("the real games need the limits of the launcher")
    arena = Path(lisjong_arena.__file__).resolve().parents[2]
    found = {
        "learning": _git(ROOT, "rev-parse", "HEAD"),
        "arena": _git(arena, "rev-parse", "HEAD"),
        "lisjong": _lisjong_native.SOURCE_REVISION,
        "bot": _json_digest(run.teacher().to_document()),
        "worker": _file_digest(run.worker),
    }
    for name, value in found.items():
        if value != getattr(run.pins, name):
            raise Stop(f"{name} is not the pinned one")
    if real and (
        _git(ROOT, "status", "--porcelain") or _git(arena, "status", "--porcelain")
    ):
        raise Stop("a checkout is not clean")
    environment = {
        "python": platform.python_version(),
        "torch": version("torch"),
        "riichienv": version("riichienv"),
    }
    if environment != {"python": PYTHON, "torch": TORCH, "riichienv": RIICHIENV}:
        raise Stop("another Python, PyTorch or RiichiEnv")
    for path, digest in (
        (run.s2_result, run.config.s2_result),
        (run.t0_records, run.config.t0_records),
    ):
        if _file_digest(path) != digest:
            raise Stop(f"{path.name} is not the fixed one")
    return {**found, **environment, "config": run.config.digest()}


def memory(run: Run) -> dict:
    """The launcher, this step and four teachers together stay inside the limit."""
    limits = run.config.limits

    class Here:
        cgroup_memory_bytes = limits.step_bytes(run.teacher().limits.memory_bytes)
        cgroup_swap_bytes = 0

    return own_cgroup(Here)


def check(run: Run) -> dict:
    """No log is opened: identities, limits, and the network in both languages."""
    found = identities(run)
    train = run.tables()
    with run.raws(train) as raws:
        raws.check()
    decisions = [
        fit.Scored(
            tuple(range(n)),
            tuple((7 * i % 11) / 11 for i in range(inputs.SHARED)),
            tuple(
                tuple((i * j % 13) / 13 for j in range(inputs.COLUMNS["turn"]))
                for i in range(n)
            ),
        )
        for n in range(2, 15)
    ]
    gap = 0.0
    for width in run.config.plan.widths:
        weights = fit.parameters(inputs.SHARED, inputs.COLUMNS["turn"], width, 0)
        model = fit.to_bytes(weights)
        scores = fit.score(fit.from_bytes(model), decisions)
        gap = max(gap, fit.same_in_rust(run.worker, model, decisions, scores))
    return {"identities": found, "train_games": len(train), "rust_difference": gap}


# -- TRAIN -----------------------------------------------------------------------------


def _restore(job) -> dict:
    run, table, saved = job
    with run.raws([table]) as raws:
        return td.same_as_t0(table, raws, saved)


def restore(run: Run) -> dict:
    train = run.tables()
    saved = [json.loads(x) for x in run.t0_records.read_bytes().splitlines()]
    if [s["game_id"] for s in saved] != [t.game.game_id for t in train]:
        raise Stop("T0 has other TRAIN games")
    jobs = ((run, t, s) for t, s in zip(train, saved, strict=True))
    done = list(pool(run, _restore, jobs))
    return {
        "tables": len(done),
        "choices": sum(d["choices"] for d in done),
        "turns": sum(d["turns"] for d in done),
        "unresolved": sum(d["unresolved"] for d in done),
    }


def ask_scripts(run: Run, scripts, twice) -> dict:
    """The teacher on whole seats. Nothing of it may be left behind."""
    bot = run.teacher()
    launch = run.launch
    if launch is None:
        scope = own_scope()

        def launch(script):
            return SandboxedBot(bot, script.seat, scope)

    asker = td.Asker(
        launch,
        _json_digest(bot.to_document()),
        run.answers,
        start_seconds=bot.limits.start_seconds,
        reply_seconds=bot.limits.reply_seconds,
        workers=run.config.limits.workers,
    )
    found = asker.tables(scripts, twice)
    if run.launch is None and teacher_units(os.getpid()):
        raise Stop("a teacher is still there")
    return found


def ask(run: Run, tables, raws, twice) -> dict:
    scripts = ((t.game.game_id, td.script_of(t, raws)) for t in tables)
    found = ask_scripts(run, scripts, twice)
    games = [t.game.game_id for t in tables]
    return found | {"files": td.answers_digest(run.answers, games)}


def asked_tables(run: Run) -> dict[str, list[str]]:
    """The games that each asking step has to have asked."""
    train = [t.game.game_id for t in run.tables()]
    first = tp.first_tables(train, run.config.plan.first_tables)
    return {
        "ask-first": first,
        "ask-rest": [g for g in train if g not in first],
        "select": [t.game.game_id for t in run.tables(s2_data.SELECT)],
    }


def same_answers(run: Run, *steps: str) -> None:
    """The answers of these steps are the bytes that the steps recorded."""
    games = asked_tables(run)
    for name in steps:
        record = run.record(name)
        record = record["asked"] if name == "select" else record
        if td.answers_digest(run.answers, games[name]) != record["files"]:
            raise Stop("an answer changed after it was saved")


def _ask_train(run: Run, first: bool) -> dict:
    train, plan = run.tables(), run.config.plan
    games = [t.game.game_id for t in train]
    early = set(tp.first_tables(games, plan.first_tables))
    mine = [t for t in train if (t.game.game_id in early) is first]
    twice = tp.replayed(games, plan.replayed_seats)
    if first:
        run.answers.mkdir()
    with run.raws(train) as raws:
        found = ask(run, mine, raws, twice)
    again = sum(g in {t.game.game_id for t in mine} for g, _ in twice)
    seats = tp.SEATS * len(mine)
    if (found["seats"], found["asked"]) != (seats, seats + again):
        raise Stop("not every seat was asked")
    return found


def seat(run: Run) -> dict:
    """One TRAIN seat, before the run: the teacher leaves out exactly the riichi of the
    named turn, whose waits are used up, and passes every check elsewhere."""
    found = identities(run)
    named = run.target.read_bytes()
    if sha256(named).hexdigest() != run.target_pin:
        raise Stop("this is not the seat that was fixed")
    [[_, gid, number, _, index, *_]] = json.loads(named)
    [table] = [t for t in run.tables() if t.game.game_id == gid]
    with run.raws([table]) as raws:
        game = td.script_of(table, raws)
    run.answers.mkdir()
    asked = ask_scripts(run, [(gid, replace(game, seats=(game.seats[number],)))], set())
    answers = td.saved(run.answers, gid, number, found["bot"]).values()
    left = [
        (a["prefix_event_index"], td.left_out(a["supplied"], a["declarations"]))
        for a in answers
        if a["supplied"]
    ]
    if left != [(index, "all")]:
        raise Stop("the teacher does not differ as expected; the run must not start")
    return {"identities": found, "target": run.target_pin, "left_out": 1, **asked}


# -- learning --------------------------------------------------------------------------


def _left(gid: str, found) -> list[tuple]:
    return [(gid, t.left_out, t.families) for t in found if t.left_out]


def counted_left(items: list[tuple], scope: ts.Scope) -> dict:
    """The turns whose riichi got a zero: all, those of a network, and their tables."""
    out = {}
    for kind in td.LEFT_OUT:
        mine = [(gid, families) for gid, k, families in items if k == kind]
        inside = [gid for gid, families in mine if scope.head(families) is not None]
        out[kind] = {
            "decisions": len(mine),
            "tables": len({gid for gid, _ in mine}),
            "of_a_network": len(inside),
            "tables_of_a_network": len(set(inside)),
        }
    return out


def _families(job):
    run, table, identity = job
    with run.raws([table]) as raws:
        found, unresolved = td.taught(table, raws, run.answers, identity)
    gid = table.game.game_id
    rows = [(gid, t.families, t.chosen_family) for t in found]
    return rows, unresolved, _left(gid, found)


def _encode(job):
    run, table, identity, scope, number = job
    with run.raws([table]) as raws:
        found, _ = td.taught(table, raws, run.answers, identity)
    return td.flat(td.encoded(found, scope), number)


def _head(run: Run, name: str) -> fit.Head:
    folder = run.out / "train" / name
    return fit.Head(folder, inputs.SHARED, inputs.COLUMNS[name])


def _train(job):
    """One fit. A curve if some tables are held out, else the final weights."""
    run, name, tables, held, width, init, epochs = job
    head = _head(run, name)
    rest = head.of_tables(set(tables) - set(held))
    if not held:
        weights, _ = fit.train(head, rest, width, init, epochs)
        return fit.to_bytes(weights)
    _, curve = fit.train(head, rest, width, init, epochs, head.of_tables(held))
    return curve


def _train_linear(job):
    run, name, tables = job
    head = _head(run, name)
    weights, record = fit.train_linear(head, head.of_tables(tables))
    return fit.to_bytes(weights), record


def _compare(job) -> float:
    """PyTorch and Rust on the held-out tables, before SELECT can be opened."""
    run, name, model, held = job
    head = _head(run, name)
    found = []
    for i in head.of_tables(held).tolist():
        start, n = int(head.start[i]), int(head.count[i])
        found.append(
            fit.Scored(
                tuple(range(n)),
                tuple(head.shared[i].tolist()),
                tuple(map(tuple, head.rows[start : start + n].tolist())),
            )
        )
    data = (run.out / "models" / name / model).read_bytes()
    return fit.same_in_rust(
        run.worker, data, found, fit.score(fit.from_bytes(data), found)
    )


def best_epoch(curves: list[list[float]]) -> tuple[int, float]:
    """The earliest epoch with the smallest mean of the starts."""
    means = [sum(losses) / len(losses) for losses in zip(*curves, strict=True)]
    least = min(means)
    return means.index(least) + 1, least


def decided(curves: dict[str, list[float]], plan) -> tuple[dict[str, int], int]:
    """The epochs of every size and width, and the width, from the curves alone."""
    best = {
        (n, w): best_epoch([curves[tp.model_name(n, w, i)] for i in tp.INITS])
        for n in (plan.tables, plan.half_tables)
        for w in plan.widths
    }
    # The width of the smaller loss with every table; the narrow one of a tie.
    width = min(plan.widths, key=lambda w: (best[plan.tables, w][1], w))
    return {f"{n}-{w}": epoch for (n, w), (epoch, _) in best.items()}, width


def write_heads(run: Run, tables, identity: str, scope) -> dict[str, int]:
    """The training files, table by table in the order of the split."""
    folder, counts = run.out / "train", dict.fromkeys(scope.heads, 0)
    folder.mkdir()
    for name in scope.heads:
        (folder / name).mkdir()
        for file in fit.FILES:
            (folder / name / fit.file_name(file)).touch(exist_ok=False)
    jobs = ((run, t, identity, scope, n) for n, t in enumerate(tables))
    for found in pool(run, _encode, jobs):
        for name, columns in found.items():
            counts[name] += len(columns["count"]) // 8
            for file, data in columns.items():
                with open(folder / name / fit.file_name(file), "ab") as handle:
                    handle.write(data)
    return counts


def learn(run: Run) -> dict:
    plan, train = run.config.plan, run.tables()
    identity = _json_digest(run.teacher().to_document())
    same_answers(run, "ask-first", "ask-rest")
    decisions, unresolved, left = [], 0, []
    jobs = ((run, t, identity) for t in train)
    for found, missed, some in pool(run, _families, jobs):
        decisions += found
        unresolved += missed
        left += some
    scope = ts.decide(decisions, unresolved, plan)
    td.create_json(run.out / "scope.json", {"kept": scope.kept, "rounds": scope.rounds})
    if not scope.heads:
        raise Stop("no network can be taught")
    if KANS & set(scope.kept):
        raise Stop("a kan is in the scope, and no network has its columns")
    counts = write_heads(run, train, identity, scope)

    games = [t.game.game_id for t in train]
    half = t0.half_games(train, run.config.data)
    sets = {
        plan.tables: (games, tp.holdout(games, plan.holdout)),
        plan.half_tables: (sorted(half), tp.holdout(half, plan.half_holdout)),
    }
    number = {g: n for n, g in enumerate(games)}
    sets = {
        size: tuple(sorted(number[g] for g in part) for part in parts)
        for size, parts in sets.items()
    }
    choices = [
        (name, size, width)
        for name in scope.heads
        for size in sets
        for width in plan.widths
    ]
    keys = [(*choice, init) for choice in choices for init in tp.INITS]
    # The longest fits first, so that four processes end together.
    keys.sort(key=lambda k: (-k[1] * k[2] * counts[k[0]], k))
    curves = dict(
        zip(
            keys,
            pool(
                run,
                _train,
                [(run, h, *sets[n], w, i, plan.epochs) for h, n, w, i in keys],
            ),
            strict=True,
        )
    )
    named = {name: {} for name in scope.heads}
    for (name, n, w, i), curve in curves.items():
        named[name][tp.model_name(n, w, i)] = curve
    epochs, widths = {}, {}
    for name in scope.heads:
        epochs[name], widths[name] = decided(named[name], plan)
    refits = [
        (run, h, sets[n][0], (), w, i, epochs[h][f"{n}-{w}"]) for h, n, w, i in keys
    ]
    models = {name: {} for name in scope.heads}
    folder = run.out / "models"
    folder.mkdir()
    for name in scope.heads:
        (folder / name).mkdir()

    def save(name, model, data):
        td.create(folder / name / model, data)
        models[name][model] = sha256(data).hexdigest()

    for (h, n, w, i), data in zip(keys, pool(run, _train, refits), strict=True):
        save(h, tp.model_name(n, w, i), data)
    solved = {}
    jobs = [(run, name, sets[plan.tables][0]) for name in scope.heads]
    for name, (data, record) in zip(
        scope.heads, pool(run, _train_linear, jobs), strict=True
    ):
        save(name, tp.LINEAR, data)
        solved[name] = record
    held = sets[plan.tables][1]
    pairs = [(run, h, m, held) for h in scope.heads for m in tp.model_names(plan)]
    gap = max(pool(run, _compare, pairs))
    heads = {
        name: {
            "decisions": counts[name],
            "width": widths[name],
            "epochs": epochs[name],
            "curves": named[name],
            "linear": solved[name],
            "models": models[name],
        }
        for name in scope.heads
    }
    document = {
        "schema": SCHEMA,
        "config": run.config.digest(),
        "teacher": identity,
        "kept": scope.kept,
        "heads": heads,
    }
    encoded = json.dumps(document, sort_keys=True).encode()
    td.create(run.out / FROZEN, encoded)
    digest = sha256(encoded).hexdigest()
    frozen(replace(run, frozen=digest))
    return {
        "decisions": counts,
        "unresolved": unresolved,
        "riichi_left_out": counted_left(left, scope),
        "rust_difference": gap,
        "frozen": digest,
    }


# -- SELECT ----------------------------------------------------------------------------


def frozen(run: Run) -> dict:
    """What `learn` froze, byte for byte as the launcher remembers it, and whole.

    Everything after `learn` goes through here: without it SELECT stays closed.
    """
    if run.frozen is None:
        raise Stop("nobody says what was frozen; SELECT stays closed")
    try:
        encoded = (run.out / FROZEN).read_bytes()
    except FileNotFoundError:
        raise Stop("the models are not frozen; SELECT stays closed") from None
    if sha256(encoded).hexdigest() != run.frozen:
        raise Stop("the frozen record is not the one that learn left")
    found, plan = json.loads(encoded), run.config.plan
    if (found["schema"], found["config"]) != (SCHEMA, run.config.digest()):
        raise Stop("frozen under another config")
    if found["teacher"] != _json_digest(run.teacher().to_document()):
        raise Stop("frozen with another teacher")
    kept = tuple(found["kept"])
    heads = ts.Scope(kept, ()).heads
    if kept != tuple(f for f in ts.FAMILIES if f in kept) or KANS & set(kept):
        raise Stop("the frozen scope is not one of the rules")
    if not heads or set(found["heads"]) != set(heads):
        raise Stop("the frozen networks are not those of the scope")
    names = set(tp.model_names(plan))
    for head, record in found["heads"].items():
        if (
            set(record["models"]) != {*names, tp.LINEAR}
            or set(record["curves"]) != names
        ):
            raise Stop("a model is missing")
        if any(len(curve) != plan.epochs for curve in record["curves"].values()):
            raise Stop("a curve is not whole")
        if (record["epochs"], record["width"]) != decided(record["curves"], plan):
            raise Stop("the width or an epoch does not follow from the curves")
        for name in record["models"]:
            model_bytes(run, found, head, name)
    return found


def model_bytes(run: Run, found: dict, head: str, name: str) -> bytes:
    data = (run.out / "models" / head / name).read_bytes()
    if sha256(data).hexdigest() != found["heads"][head]["models"][name]:
        raise Stop("a model changed after it was frozen")
    return data


def open_select(run: Run) -> dict:
    """The only way to the logs of SELECT. The mark is on the disk before it returns."""
    found = frozen(run)
    mark = {"frozen": run.frozen, "process": os.getpid()}
    try:
        td.create_json(run.out / OPENED, mark)
    except FileExistsError:
        raise Stop("SELECT was opened before; it is never opened again") from None
    return found


def opened(run: Run) -> dict:
    """The mark, which names the same frozen record."""
    mark = td.load_json(run.out / OPENED)
    if run.frozen is None or mark["frozen"] != run.frozen:
        raise Stop("SELECT was opened for other models")
    return mark


def select_raws(run: Run, tables) -> t0.Raws:
    """In this process, or in one it started, after `open_select`."""
    if opened(run)["process"] not in (os.getpid(), os.getppid()):
        raise Stop("SELECT was opened by another run")
    return run.raws(tables)


def _restore_select(job) -> dict:
    run, table, saved = job
    with select_raws(run, [table]) as raws:
        return td.same_as_s2(table, raws, saved)


def _score(job) -> tuple[list[dict], float, list[tuple]]:
    """Every model and the parent on one table; PyTorch and Rust must agree."""
    run, table, fixed = job
    scope = ts.Scope(tuple(fixed["kept"]), ())
    with select_raws(run, [table]) as raws:
        found, _ = td.taught(table, raws, run.answers, fixed["teacher"])
    policy = create_placement_aware_speed_call()
    by_head: dict[str, list] = {name: [] for name in scope.heads}
    for item, encoded in td.encoded(found, scope):
        by_head[encoded.head].append((item, encoded))
    out, gap = [], 0.0
    for name, pairs in by_head.items():
        if not pairs:
            continue
        rows = [
            {"table": table.game.game_id, **td.judged(i, e, policy), "scores": {}}
            for i, e in pairs
        ]
        asked = [fit.Scored(e.ids, e.shared, e.rows) for _, e in pairs]
        for model in (*tp.model_names(run.config.plan), tp.LINEAR):
            data = model_bytes(run, fixed, name, model)
            scores = fit.score(fit.from_bytes(data), asked)
            if model != tp.LINEAR:
                gap = max(gap, fit.same_in_rust(run.worker, data, asked, scores))
            for row, values in zip(rows, scores, strict=True):
                row["scores"][model] = values
        out += rows
    return out, gap, _left(table.game.game_id, found)


def select(run: Run) -> dict:
    found = open_select(run)
    plan, tables = run.config.plan, run.tables(s2_data.SELECT)
    saved = {
        r["game_id"]: {k: r[k] for k in t0.COUNTS}
        for r in td.load_json(run.s2_result)["games"]
        if r["split"] == s2_data.SELECT
    }
    jobs = [(run, t, saved[t.game.game_id]) for t in tables]
    restored = list(pool(run, _restore_select, jobs))
    totals = {k: sum(r[k] for r in restored) for k in restored[0]}
    share, of = plan.max_unresolved
    missed = totals["new_unresolved"]
    if missed * of > share * (totals["new_choices"] + missed):
        raise Stop("too many unresolved decisions in SELECT")
    with select_raws(run, tables) as raws:
        asked = ask(run, tables, raws, set())
    if asked["seats"] != tp.SEATS * len(tables):
        raise Stop("not every seat was asked")
    jobs = [(run, t, found) for t in tables]
    lines, gap, left = [], 0.0, []
    for rows, largest, some in pool(run, _score, jobs):
        lines += [json.dumps(r, sort_keys=True).encode() + b"\n" for r in rows]
        gap = max(gap, largest)
        left += some
    td.create(run.out / "scores.jsonl.gz", gzip.compress(b"".join(lines), 6, mtime=0))
    td.create_json(run.out / "result.json", judge(run, frozen(run)))
    return {
        "asked": asked,
        **totals,
        "decisions": len(lines),
        "riichi_left_out": counted_left(left, ts.Scope(tuple(found["kept"]), ())),
        "rust_difference": gap,
    }


def judge(run: Run, found: dict) -> dict:
    """The verdicts, from the saved decisions alone."""
    mark = opened(run)
    with gzip.open(run.out / "scores.jsonl.gz") as handle:
        decisions = [json.loads(line) for line in handle]
    tables = [t.game.game_id for t in run.tables(s2_data.SELECT)]
    widths = {name: record["width"] for name, record in found["heads"].items()}
    heads = stats.result(decisions, tables, widths, run.config.plan)
    return {
        "schema": SCHEMA,
        "config": run.config.digest(),
        "frozen": mark["frozen"],
        "scores": _file_digest(run.out / "scores.jsonl.gz"),
        "heads": heads,
        "stage_c": [name for name, h in heads.items() if h["enters_stage_c"]],
    }


def verify(run: Run) -> dict:
    """Every number again from what was saved. Opens no log and asks nobody."""
    found = frozen(run)
    encoded = (run.out / "result.json").read_bytes()
    if json.dumps(judge(run, found), sort_keys=True).encode() != encoded:
        raise Stop("the result does not follow from the saved decisions")
    # Every seat that had to be asked, not only those with a scored decision.
    games = [g for part in asked_tables(run).values() for g in part]
    files = td.answer_files(run.answers, games)
    if {p.name for p in run.answers.iterdir()} != {p.name for p in files}:
        raise Stop("the answers are not those of every seat")
    same_answers(run, "ask-first", "ask-rest", "select")
    select = set(asked_tables(run)["select"])
    seats = {}
    for gid in games:
        for number in range(tp.SEATS):
            answers = td.saved(run.answers, gid, number, found["teacher"])
            if gid in select:
                seats[gid, number] = answers
    with gzip.open(run.out / "scores.jsonl.gz") as handle:
        for line in handle:
            d = json.loads(line)
            answer = seats[d["table"], d["seat"]][d["round"], d["prefix"]]
            shares = [list(x) for x in zip(d["ids"], d["target"], strict=True)]
            if (
                sorted(answer["probabilities"]) != shares
                or answer["chosen"] != d["teacher"]
                or d.get("left_out")
                != td.left_out(answer["supplied"], answer["declarations"])
            ):
                raise Stop("a scored decision differs from the saved answer")
    return {"result": sha256(encoded).hexdigest(), "seats": tp.SEATS * len(games)}


# -- one step --------------------------------------------------------------------------


def output_bytes(out: Path) -> int:
    return sum(p.stat().st_size for p in out.rglob("*") if p.is_file())


def step(run: Run, name: str) -> dict:
    """The steps before it are done, and it was not started before."""
    order = (SEAT,) if name == SEAT else STEPS
    at = order.index(name)
    missing = [s for s in order[:at] if not (run.out / f"step-{s}.json").is_file()]
    if missing:
        raise Stop(f"{missing[0]} is not done")
    if not at:
        run.out.mkdir()
    try:
        td.create_json(run.out / f"started-{name}.json", {"process": os.getpid()})
    except FileExistsError:
        raise Stop(f"{name} was started before; nothing is repeated") from None
    began = time.clock_gettime(time.CLOCK_MONOTONIC_RAW)
    group = memory(run) if run.confined else None
    if at:
        identities(run)
    found = {
        "check": check,
        "restore": restore,
        "ask-first": lambda r: _ask_train(r, True),
        "ask-rest": lambda r: _ask_train(r, False),
        "learn": learn,
        "select": select,
        "verify": verify,
        SEAT: seat,
    }[name](run)
    size = output_bytes(run.out)
    if size + run.config.limits.record_bytes > run.config.limits.output_bytes:
        raise Stop("too much output")
    record = {
        **found,
        "seconds": time.clock_gettime(time.CLOCK_MONOTONIC_RAW) - began,
        "memory_peak": cgroup_peak(group),
        "output_bytes": size,
    }
    td.create_json(run.out / f"step-{name}.json", record)
    return record


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("step", choices=(*STEPS, SEAT))
    for name in ("source", "s2_result", "t0_records", "bot", "worker", "out"):
        p.add_argument(name, type=Path)
    for pin in ("learning", "arena", "lisjong", "bot", "worker"):
        p.add_argument(f"--{pin}-pin", required=True)
    p.add_argument("--frozen-pin", help="for select and verify: the record of learn")
    p.add_argument("--target", type=Path, help="for seat: the file that names it")
    return p


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    forbid_network()
    fit.one_thread()
    pins = Pins(*(getattr(args, f"{n}_pin") for n in Pins.__dataclass_fields__))
    run = Run(
        args.source.absolute(),  # links stay visible, for `Raws` to refuse
        args.s2_result.resolve(),
        args.t0_records.resolve(),
        args.bot.resolve(),
        args.worker.resolve(),
        args.out.resolve(),
        pins,
        args.frozen_pin,
        target=args.target,
    )
    print(json.dumps(step(run, args.step)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
