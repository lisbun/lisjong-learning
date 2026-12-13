"""Issue #17: the monzen gate G-v1 on the saved TRAIN games. Diagnosis only.

Reconstructs the eight TRAIN games of the initial run (#1) once, through the path of
#12 stage C and #15 (`compare_genbutsu.reconstruct`), keeping every observed decision
of every seat in memory. VALIDATION rows, games and raw logs are never opened.

0. Identity and reproduction. The saved run, the old v1 worker, stage A / C, the
   completed #15 comparison and its `model.v2.txt`, Arena, RiichiEnv, native and the
   whole lisjong tree must match their fixed identities. Reconstructed rows must equal
   `train.rows`. The new worker must answer the saved v1 model exactly as the old one
   and the v2 in-sample strata of #15 must be reproduced.
1. G-v1 (`adapters.monzen_gate`) on every decision. Coverage, exclusion reasons, seat-
   hand opportunities and exits. On G rows only: the fixed parent's choice (Arena
   `placement-aware-speed-call`, one instance per game and seat), the saved v1 and v2
   choices and cross-entropy, structural shanten and visible ukeire, and the v1
   feature vectors (`lisjong-learning features`) for collisions and the tie rule.
2. A pre-registered rule recommends the next step. It is not a test, an adoption or a
   strength claim. No fit, no new data, no game.

Nothing but `result.json` is written. Linux only (`resource`). See docs/monzen-gate.md.
"""

import argparse
import json
import math
import re
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

import lisjong
from lisjong.policy_contract import RiichiAction, execute_policy

from adapters.discard_policy import _action, parse_scores, training_row
from adapters.monzen_gate import (
    GATE_VERSION,
    MAX_OWN_DISCARD_ORDINAL,
    REASONS,
    closed_turn,
    evaluate,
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
    _tree_digest,
    load_manifest,
    split_row,
)
from adapters.worker import WorkerError, _environment
from scripts import compare_genbutsu as cg
from scripts import diagnose_shanten as stage_a
from scripts import diagnose_ukeire as stage_c

SCHEMA = "lisjong-learning-monzen-gate-diagnosis-v1"
_SHA256 = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class Expected:
    """Identities fixed before any reconstruction (#1, #12 and #15 records)."""

    compare_result: str = (
        "e89cbd0a5a5831f616eda19dbb8b05dbaafd0915a4f9cc33e4c132fdd83c9c43"
    )
    model_v2: str = "7a66d5fcca66d6b8d1d4b4a2a3642f43d7f798b7b0d01b8368656395851dc4b8"
    # Every *.py of the lisjong package at c0bf758 (the parent and all it imports).
    lisjong_tree: str = (
        "0112e186153569791c96e8dc1ae512047ad44ac1b5161462775bd535c062a53c"
    )
    parent_policy: str = "placement-aware-speed-call"
    gate_version: str = GATE_VERSION
    max_own_discard_ordinal: int = MAX_OWN_DISCARD_ORDINAL


@dataclass(frozen=True)
class Limits:
    """Field names match `adapters.run._Meter`."""

    max_run_seconds: float = 1800
    max_host_rss_bytes: int = 2 << 30
    score_timeout_seconds: float = 5
    features_timeout_seconds: float = 60
    max_features_output_bytes: int = 16 << 20
    max_output_bytes: int = 1 << 20
    min_free_disk_bytes: int = 1 << 30


@dataclass(frozen=True)
class Rule:
    """Pre-registered rule as exact fractions. Development heuristics, not tests."""

    # Support for a same-G local versus semantic BC with LOGO on these TRAIN games.
    min_g_rows: int = 300
    min_rows_per_game: int = 20
    min_games: int = 6
    # Flags. They inform the next plan; none of them changes the support outcome.
    # Teacher and parent agree on the base tile kind in at least this share of G rows.
    low_divergence_kind_agreement: tuple[int, int] = (90, 100)
    # The teacher's v1 vector is shared with a lower action ID in this share or more.
    unreachable_share: tuple[int, int] = (10, 100)
    # Seat-hands with at least one G decision, below this share of seat-hands.
    low_coverage_share: tuple[int, int] = (30, 100)


@dataclass(frozen=True)
class Config:
    compare: cg.Config = field(default_factory=lambda: cg.CONFIG)
    expected: Expected = field(default_factory=Expected)
    limits: Limits = field(default_factory=Limits)
    rule: Rule = field(default_factory=Rule)

    def digest(self) -> str:
        return _json_digest(asdict(self))


CONFIG = Config()
POLICIES = ("teacher", "parent", "v1", "v2")
UNVERIFIED = (
    "teacher agreement and cross-entropy are not playing strength",
    "the parent's choice is replayed on teacher states it did not reach itself",
    "v1 and v2 were fitted on these TRAIN rows: their figures are in-sample",
    "G-v1 bounds are an experimental scope, not a safety guarantee",
    "outcomes after a decision (tenpai, riichi acceptance, wins) are not measured",
    (
        "seat-hand shares are over seat-hands with an observed own turn, not over"
        " every started seat-hand (that count is not computed)"
    ),
    (
        "coverage and first opportunities describe teacher states, not what a"
        " learned policy would reach"
    ),
)


def _at_least(num: int, den: int, fraction: tuple[int, int]) -> bool:
    return den > 0 and num * fraction[1] >= fraction[0] * den


def _ratio(num: int, den: int) -> float | None:
    return num / den if den else None


def _mean(values) -> float | None:
    values = list(values)
    return math.fsum(values) / len(values) if values else None


def _kind(action_id: int) -> int:
    return stage_a._base(action_id // 2)


def feature_vectors(worker, requests: list[bytes], limits: Limits) -> list[dict]:
    """The worker's v1 vectors per label-free `D1` request, in one batch process."""
    for r in requests:
        if not r.startswith(b"D1 ") or not r.endswith(b"\n"):
            raise ValueError("label or other version must not reach the worker")
    try:
        done = subprocess.run(
            [*worker, "features"],
            input=b"".join(requests),
            capture_output=True,
            check=False,
            timeout=limits.features_timeout_seconds,
            env=_environment(),
        )
    except subprocess.TimeoutExpired as error:
        raise WorkerError("features timed out") from error
    if done.returncode != 0 or done.stderr:
        raise WorkerError("features failed")
    if len(done.stdout) > limits.max_features_output_bytes:
        raise WorkerError("features output too large")
    lines = done.stdout.split(b"\n")
    if lines[-1] != b"" or len(lines) - 1 != len(requests):
        raise WorkerError("features answered a different number of requests")
    out = []
    for request, line in zip(requests, lines[:-1], strict=True):
        _, _, legal = stage_a.parse_request(request)
        fields = line.split(b" ")
        if fields[0] != b"F1" or len(fields) != 1 + len(legal):
            raise WorkerError("invalid features line")
        vectors = {}
        for pair in fields[1:]:
            key, _, raw = pair.partition(b":")
            values = tuple(float(v) for v in raw.split(b","))
            if len(values) != 8 or not all(map(math.isfinite, values)):
                raise WorkerError("invalid feature vector")
            vectors[int(key)] = values
        if sorted(vectors) != sorted(legal):
            raise WorkerError("feature candidates differ from the request")
        out.append(vectors)
    return out


@dataclass(frozen=True)
class Collision:
    k: int  # legal candidates sharing the teacher's vector, the teacher included
    unreachable: bool  # one of them has a lower action ID: the tie rule never picks it
    v1_tie: bool  # the saved v1's maximum logit is shared by two or more candidates


def collision(vectors: dict, teacher: int, scores: dict) -> Collision:
    same = [a for a, x in vectors.items() if x == vectors[teacher]]
    top = max(scores.values())
    return Collision(
        k=len(same),
        unreachable=min(same) < teacher,
        v1_tie=sum(v == top for v in scores.values()) > 1,
    )


def _seat_hand(index: int, d) -> tuple:
    r = d.input.round
    return (index, r.round_wind.value, r.hand_number, r.honba, int(d.input.self_seat))


@dataclass
class _Hand:
    """Per seat and hand, in observation order. Counts only; no tiles kept."""

    bot: int
    haipai: int | None = None  # pre-draw shanten at the first turn, if closed
    first_seen: bool = False
    g_ordinals: list = field(default_factory=list)
    first_tenpai_discard: int | None = None
    first_riichi_legal: int | None = None
    teacher_riichi: bool = False
    exit_reason: str | None = None
    reentry_g: int = 0


def _haipai_bin(value: int | None) -> str:
    if value is None:
        return "unknown"
    return str(value) if value < 5 else "5+"


class Tally:
    """Counts for one group of G rows. Every rate keeps its numerator and denominator."""

    def __init__(self):
        self.rows = 0
        self.legal = 0
        self.kinds = 0
        self.exact = Counter()
        self.same_kind = Counter()
        self.loss = {"v1": [], "v2": []}
        self.uniform = []
        self.ln_k = []
        self.collision = Counter()
        self.min_shanten = Counter()
        self.shanten_loss = Counter()
        self.ukeire = Counter()
        self.ukeire_loss = Counter()

    def add(self, row: dict) -> None:
        self.rows += 1
        self.legal += row["legal"]
        self.kinds += row["kinds"]
        choices = row["choices"]
        for i, a in enumerate(POLICIES):
            for b in POLICIES[i + 1 :]:
                key = f"{a}_{b}"
                self.exact[key] += choices[a] == choices[b]
                self.same_kind[key] += _kind(choices[a]) == _kind(choices[b])
        for m in ("v1", "v2"):
            self.loss[m].append(row["loss"][m])
        self.uniform.append(math.log(row["legal"]))
        c = row["collision"]
        self.ln_k.append(math.log(c.k))
        self.collision["k_above_1"] += c.k > 1
        self.collision["teacher_unreachable"] += c.unreachable
        self.collision["v1_argmax_tie"] += c.v1_tie
        self.collision["distinguishable_ukeire"] += row["distinguishable"]
        for p in POLICIES:
            s = row["shanten"][p]
            self.min_shanten[p] += s == 0
            self.shanten_loss[p] += s
            u = row["ukeire"][p]
            if row["distinguishable"] and u is not None:
                self.ukeire[f"{p}_rows"] += 1
                self.ukeire[f"{p}_max"] += u == 0
                self.ukeire_loss[p] += u

    def document(self) -> dict:
        n = self.rows
        return {
            "rows": n,
            "mean_legal_actions": _ratio(self.legal, n),
            "mean_legal_kinds": _ratio(self.kinds, n),
            "exact_agreement": dict(self.exact),
            "kind_agreement": dict(self.same_kind),
            "cross_entropy": {m: _mean(v) for m, v in self.loss.items()},
            "uniform_cross_entropy": _mean(self.uniform),
            "collision_lower_bound_mean_ln_k": _mean(self.ln_k),
            "collision": dict(self.collision),
            # Minimum structural shanten among the legal discards; loss in steps.
            "min_shanten_choices": dict(self.min_shanten),
            "shanten_loss_sum": dict(self.shanten_loss),
            # Rows where visible ukeire differs among minimum-shanten discards: choices
            # that are minimum shanten, of them maximum ukeire, and the ukeire gap sum.
            "ukeire": dict(self.ukeire),
            "ukeire_loss_sum": dict(self.ukeire_loss),
        }


def _group(rows, key) -> dict:
    out = defaultdict(Tally)
    for r in rows:
        out[key(r)].add(r)
    return {str(k): t.document() for k, t in sorted(out.items())}


def judge(coverage: dict, g: dict, per_game: dict, rule: Rule) -> dict:
    n = g["rows"]
    rows_per_game = [doc["rows"] for doc in per_game.values()]
    games_ok = sum(r >= rule.min_rows_per_game for r in rows_per_game)
    support = n >= rule.min_g_rows and games_ok >= rule.min_games
    flags = []
    if _at_least(
        g["kind_agreement"].get("teacher_parent", 0),
        n,
        rule.low_divergence_kind_agreement,
    ):
        flags.append("low_teacher_parent_divergence")
    if _at_least(
        g["collision"].get("teacher_unreachable", 0), n, rule.unreachable_share
    ):
        flags.append("local_features_cannot_express_teacher")
    # Denominator: seat-hands with at least one observed own turn (not every start).
    hands = coverage["seat_hands"]
    if not _at_least(hands["with_g"], hands["with_own_turn"], rule.low_coverage_share):
        flags.append("low_g_coverage_review_boundary")
    return {
        "support": {
            "g_rows": n,
            "games_with_min_rows": games_ok,
            "rows_per_game": rows_per_game,
            "met": support,
        },
        "flags": flags,
        "coverage_share_denominator": "seat_hands.with_own_turn",
        "recommendation": (
            "design_same_g_bc_comparison_on_train"
            if support
            else "propose_data_plan_before_fit"
        ),
    }


def _reconstruct(train_games, rows, entries, by_id, raw_dir, materialize, check):
    """`compare_genbutsu.reconstruct`, also keeping every observation per game."""
    observed = defaultdict(list)

    def tap(events, **kw):
        inner = kw["decision_observer"]

        def observe(obs):
            inner(obs)  # identity checks first
            observed[kw["game_id"]].append(obs)

        return materialize(events, **{**kw, "decision_observer": observe})

    train, record = cg.reconstruct(
        train_games,
        rows,
        entries,
        by_id,
        raw_dir,
        tap,
        frozenset(gid for _, gid, _ in train_games),
        check,
    )
    return train, record, observed


def reproduce(worker, old_worker, models, train, train_rows, saved_15, limits, meter):
    """Old and new worker answer the saved v1 model alike; #15's v2 strata reproduce.

    Returns the v1 scores (choices, losses), the parsed v1 lines and the v2 scores.
    """
    model_v1, model_v2 = models
    check = meter.check
    requests = [split_row(r)[1] for r in train_rows]
    old, meter.worker["old_worker_score_v1"] = cg.responses(
        old_worker, model_v1, requests, limits, check
    )
    new, meter.worker["new_worker_score_v1"] = cg.responses(
        worker, model_v1, requests, limits, check
    )
    if old != new:
        raise Stop("new worker answers the saved v1 model differently")
    parsed_v1 = [parse_scores(line, r.legal) for line, r in zip(new, train)]
    v1 = cg.Scored(
        tuple(c for c, _ in parsed_v1),
        tuple(cg._loss(s, r.label) for (_, s), r in zip(parsed_v1, train)),
    )
    usage = {}
    v2 = cg.score(worker, model_v2, train, limits, check, usage)
    meter.worker["score_v2"] = usage["usage"]
    strata = json.loads(json.dumps(cg.by_stratum(train, {"v1": v1, "v2": v2})))
    if strata != saved_15["train"]["in_sample_by_stratum"]:
        raise Stop("#15 TRAIN in-sample strata are not reproduced")
    return v1, parsed_v1, v2


@dataclass
class Scan:
    items: list  # (row index, seat-hand key, own discard ordinal), observation order
    hands: dict  # seat-hand key -> _Hand
    kinds: Counter  # observed decisions by kind
    reasons: Counter  # gate reasons of own turns


def scan_gate(train_games, observed, train, check) -> Scan:
    """G-v1 on every observed decision; each G decision must be its saved TRAIN row."""
    # The very context objects the rows were paired with (same observation).
    index_of = {id(r.context): i for i, r in enumerate(train)}
    scan = Scan([], {}, Counter(), Counter())
    hands = scan.hands
    for index, gid, _ in train_games:
        for obs in observed[gid]:
            check()
            d = obs.decision
            kind = obs.decision_kind.value
            scan.kinds[kind] += 1
            key = _seat_hand(index, d)
            hand = hands.setdefault(key, _Hand(obs.bot_id))
            if type(obs.teacher_action) is RiichiAction:
                hand.teacher_riichi = True
            if kind != "turn":
                continue
            turn = closed_turn(d)
            gate = evaluate(d, turn)
            scan.reasons[gate.reason.value] += 1
            if not hand.first_seen:
                hand.first_seen = True
                if turn is not None and turn.own_discard_ordinal == 1:
                    hand.haipai = turn.pre_draw_shanten
            if turn is not None:
                o = turn.own_discard_ordinal
                if turn.tenpai_discard and hand.first_tenpai_discard is None:
                    hand.first_tenpai_discard = o
                if turn.riichi_legal and hand.first_riichi_legal is None:
                    hand.first_riichi_legal = o
            if not gate.in_g:
                if hand.g_ordinals and hand.exit_reason is None:
                    hand.exit_reason = gate.reason.value
                continue
            i = index_of.get(id(d))
            if i is None or training_row(d, obs.teacher_action) != train[i].v1:
                raise Stop("a G decision is not its saved TRAIN row")
            if train[i].stratum != "Z0" or train[i].safe:
                raise Stop("a G row carries a riichi genbutsu flag")
            if hand.first_tenpai_discard is not None:
                hand.reentry_g += 1
            hand.g_ordinals.append(turn.own_discard_ordinal)
            scan.items.append((i, key, turn.own_discard_ordinal))
    return scan


def _identity_of(config: Config, run_dir, old_worker, materialization, compare_dir):
    """Every fixed identity before the data is read; returns what the run records."""
    checked = stage_a._check_inputs(run_dir, old_worker, config.compare.stage_c.stage_a)
    environment = stage_c._check_environment(config.compare.stage_c, materialization)
    exp = config.expected
    path = compare_dir / "result.json"
    if _file_digest(path) != exp.compare_result:
        raise Stop("#15 comparison result differs from the recorded one")
    saved = json.loads(path.read_bytes(), object_pairs_hook=_strict)
    if (
        saved.get("schema") != cg.SCHEMA
        or saved.get("status") != "completed"
        or saved["config"]["sha256"] != config.compare.digest()
        or saved["artifacts"]["model.v2.txt"]["sha256"] != exp.model_v2
        or _file_digest(compare_dir / "model.v2.txt") != exp.model_v2
    ):
        raise Stop("not the completed #15 comparison and its v2 model")
    if _tree_digest(lisjong) != exp.lisjong_tree:
        raise Stop("lisjong differs from the pinned tree")
    if (GATE_VERSION, MAX_OWN_DISCARD_ORDINAL) != (
        exp.gate_version,
        exp.max_own_discard_ordinal,
    ):
        raise Stop("gate version differs")
    return checked, environment, saved


def diagnose(
    run_dir: Path,
    compare_dir: Path,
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
    from lisjong_arena.policy_catalog import POLICY_CATALOG
    from lisjong_arena.riichilab_source_pilot import materialization

    materialize_game = materialize_game or materialization.materialize_game
    fixed = config == CONFIG
    limits, rule = config.limits, config.rule
    run_dir, compare_dir, raw_dir, out = (
        Path(p).resolve() for p in (run_dir, compare_dir, raw_dir, out)
    )
    _check_output(out)
    if shutil.disk_usage(out.parent).free < limits.min_free_disk_bytes:
        raise Stop("free disk below the limit")
    meter = _Meter(limits)
    check = meter.check

    with meter.stage("preflight"):
        if type(worker_sha256) is not str or not _SHA256.fullmatch(worker_sha256):
            raise Stop("the new worker's SHA-256 must be fixed in advance")
        if _file_digest(worker[0]) != worker_sha256:
            raise Stop("new worker differs from the fixed identity")
        code = _provenance(worker, require_clean=fixed)
        checked, environment, saved_15 = _identity_of(
            config, run_dir, old_worker, materialization, compare_dir
        )
        record = checked["record"]
        if fixed != (record["data_kind"] == "riichilab"):
            raise Stop("real data only with the fixed config")
        create_parent = POLICY_CATALOG[config.expected.parent_policy].factory
        _, games = load_manifest((run_dir / "manifest.json").read_bytes(), PLAN)
        inputs = {
            "run.json": run_dir / "run.json",
            **{n: run_dir / n for n in ("manifest.json", "train.rows", "model.txt")},
            "compare_result": compare_dir / "result.json",
            "model.v2.txt": compare_dir / "model.v2.txt",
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
            "compare_result_sha256": config.expected.compare_result,
            "model_v2_sha256": config.expected.model_v2,
            "lisjong_tree_sha256": config.expected.lisjong_tree,
            "old_worker_sha256": checked["identity"]["worker_sha256"],
            "new_worker_sha256": worker_sha256,
            "parent_policy": config.expected.parent_policy,
            "gate_version": GATE_VERSION,
        },
        "unverified": list(UNVERIFIED),
        "validation": {"opened": False},
    }
    try:
        by_id = {g.game_id: g for g in games}
        entries = {g["game_id"]: g for g in record["games"]}
        train_games = checked["train_games"]
        train_rows = (run_dir / "train.rows").read_bytes().splitlines(keepends=True)
        model_v1 = (run_dir / "model.txt").read_bytes()
        model_v2 = (compare_dir / "model.v2.txt").read_bytes()

        # ---- phase 0: identity and reproduction (TRAIN only) ----
        with meter.stage("reconstruct_train"):
            train, result["reconstruction"], observed = _reconstruct(
                train_games,
                train_rows,
                entries,
                by_id,
                raw_dir,
                materialize_game,
                check,
            )
        with meter.stage("reproduce"):
            v1, parsed_v1, v2 = reproduce(
                worker,
                old_worker,
                (model_v1, model_v2),
                train,
                train_rows,
                saved_15,
                limits,
                meter,
            )
        result["reproduction"] = {
            "train_rows_byte_identical": True,
            "old_and_new_worker_s1_identical_rows": len(train_rows),
            "v2_in_sample_strata_reproduced": True,
        }

        # ---- phase 1: G on every observed decision ----
        with meter.stage("gate"):
            scan = scan_gate(train_games, observed, train, check)
        kinds, reasons, hands, g_items = (
            scan.kinds,
            scan.reasons,
            scan.hands,
            scan.items,
        )
        observed.clear()

        with meter.stage("parent_and_features"):
            parents = {}
            g_requests = [split_row(train[i].v1)[1] for i, _, _ in g_items]
            vectors = feature_vectors(worker, g_requests, limits)
            rows = []
            for (i, key, ordinal), request, vec in zip(
                g_items, g_requests, vectors, strict=True
            ):
                check()
                r = train[i]
                d = r.context
                seat = (key[0], key[4])
                if seat not in parents:  # one instance per game and seat, as in D18
                    parents[seat] = create_parent()
                actions = {_action(a): a for a in d.legal_actions}
                parent = _action(execute_policy(parents[seat], d))
                choices = {
                    "teacher": r.label,
                    "parent": parent,
                    "v1": v1.choices[i],
                    "v2": v2.choices[i],
                }
                if not set(choices.values()) <= set(actions):
                    raise Stop("a choice outside the legal set")
                _, hand_ids, legal = stage_a.parse_request(request)
                shanten = stage_a.post_discard_shanten(hand_ids, legal)
                low = min(shanten.values())
                facts = {
                    p: stage_c.ukeire_facts(d, r.label, choices[p], shanten)
                    for p in POLICIES
                }
                if any(f.riichi or f.genbutsu_legal for f in facts.values()):
                    raise Stop("riichi information on a G row")
                star = facts["teacher"].u_star
                rows.append(
                    {
                        "game": key[0],
                        "bot": hands[key].bot,
                        "haipai": _haipai_bin(hands[key].haipai),
                        "ordinal": ordinal,
                        "legal": len(legal),
                        "kinds": len({_kind(a) for a in legal}),
                        "choices": choices,
                        "loss": {"v1": v1.losses[i], "v2": v2.losses[i]},
                        "collision": collision(vec, r.label, parsed_v1[i][1]),
                        "shanten": {p: shanten[choices[p]] - low for p in POLICIES},
                        "distinguishable": facts["teacher"].distinguishable,
                        "ukeire": {
                            p: None if facts[p].v1_u is None else star - facts[p].v1_u
                            for p in POLICIES
                        },
                    }
                )

        with meter.stage("summarize"):
            all_hands = len(hands)
            with_g = [h for h in hands.values() if h.g_ordinals]
            turn_hands = [h for h in hands.values() if h.first_seen]
            coverage = {
                "decisions": dict(kinds),
                "turn_reasons": {r.value: reasons[r.value] for r in REASONS},
                # A seat-hand is (game, wind, round, honba, seat). `observed`: any
                # decision of that seat was observed in the reconstruction;
                # `with_own_turn`: at least one own `turn` (the share denominator).
                # Seat-hands with no observed decision are not counted anywhere.
                "seat_hands": {
                    "denominator": "with_own_turn",
                    "observed": all_hands,
                    "with_own_turn": len(turn_hands),
                    "without_own_turn": all_hands - len(turn_hands),
                    "with_g": len(with_g),
                    "g_decisions_per_hand_with_g": _ratio(
                        sum(len(h.g_ordinals) for h in with_g), len(with_g)
                    ),
                    "with_reentry_g": sum(h.reentry_g > 0 for h in with_g),
                    "reentry_g_decisions": sum(h.reentry_g for h in with_g),
                    "exit_reasons": dict(
                        Counter(h.exit_reason or "no_later_turn" for h in with_g)
                    ),
                    "haipai_shanten": dict(
                        Counter(_haipai_bin(h.haipai) for h in turn_hands)
                    ),
                    "first_tenpai_discard_ordinal": dict(
                        Counter(str(h.first_tenpai_discard) for h in turn_hands)
                    ),
                    "first_riichi_legal_ordinal": dict(
                        Counter(str(h.first_riichi_legal) for h in turn_hands)
                    ),
                    "teacher_riichi": sum(h.teacher_riichi for h in turn_hands),
                },
            }
            overall = Tally()
            for r in rows:
                overall.add(r)
            g_doc = overall.document()
            by_game = _group(rows, lambda r: r["game"])
            for index, gid, _ in train_games:
                by_game.setdefault(str(index), Tally().document())
            result["coverage"] = coverage
            result["g"] = {
                "overall": g_doc,
                "by_game": {k: by_game[k] for k in sorted(by_game, key=int)},
                "by_haipai_shanten": _group(rows, lambda r: r["haipai"]),
                "by_own_discard_ordinal": _group(rows, lambda r: r["ordinal"]),
                "rows_by_teacher": dict(
                    sorted(Counter(str(r["bot"]) for r in rows).items())
                ),
            }
            result["judgment"] = judge(coverage, g_doc, result["g"]["by_game"], rule)
        after = {k: _file_digest(p) for k, p in inputs.items()}
        if after != before:
            raise Stop("an input changed during the run")
        result["inputs_unchanged"] = sorted(after)
        result["status"] = "completed"
    except Exception as error:  # any failure stops the diagnosis
        result["status"] = "stopped"
        result["stop_reason"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        result["resources"] = meter.report(out)
        data = json.dumps(result, indent=2, sort_keys=True).encode()
        if len(data) > limits.max_output_bytes:
            result = {k: result[k] for k in ("schema", "config", "resources")} | {
                "validation": {"opened": False},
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
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("compare_dir", type=Path)
    parser.add_argument("raw_dir", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--worker", required=True)
    parser.add_argument("--worker-sha256", required=True)
    parser.add_argument("--old-worker", required=True)
    args = parser.parse_args(argv)
    result = diagnose(
        args.run_dir,
        args.compare_dir,
        args.raw_dir,
        args.out,
        (args.worker,),
        (args.old_worker,),
        worker_sha256=args.worker_sha256,
    )
    print(json.dumps(result["judgment"], indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
