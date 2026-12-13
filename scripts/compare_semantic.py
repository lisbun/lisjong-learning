"""Issue #19: same-G behaviour cloning, local C0 against semantic C2, LOGO on TRAIN.

The plan is BC comparison plan v0 + v1 of #17 and its focused review (see
docs/monzen-bc-comparison.md). Exploratory teacher imitation only: no strength,
adoption or Development claim. VALIDATION rows, games and raw logs are never opened.

0. Identity and reproduction. Everything #17's diagnosis fixed (saved run, old v1
   worker, stage A / C, #15 and its v2 model, Arena, RiichiEnv, native, lisjong tree,
   gate version), the completed #17 `result.json` and its G counts. Reconstructed rows
   must equal `train.rows`; the new worker must answer the saved v1 model exactly as
   the old one and reproduce #15's v2 strata.
1. G rows. G-v1 on every observed decision (`diagnose_monzen.scan_gate`, the code of
   #17); 1,325 rows with #17's per-game counts. Each C2 row (`T3`) must project onto
   its saved `T1` row. C0 reads the saved `T1` rows unchanged.
2. Exactly 18 fits of the batch Newton method: for each of the 8 TRAIN games, C0 and
   C2 on the other seven (held-out game scored), then C0 and C2 on all of TRAIN (kept
   as `model.c0.txt` / `model.c2.txt`, outside Git). Any fit failure stops (B0).
3. Gates B1-B4 and the pre-registered recommendation; auxiliary diagnostics.

Nothing but `result.json` and the two full-TRAIN models is kept. Linux only.
"""

import argparse
import json
import math
import re
import shutil
import sys
import tempfile
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from hashlib import sha256
from itertools import pairwise
from pathlib import Path

from adapters.discard_policy import C0, C2, _action, parse_scores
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
    split_row,
)
from adapters.semantic_features import (
    COLUMNS,
    SEMANTIC_VERSION,
    project_v1,
    split_row_v3,
    training_row_v3,
)
from adapters.worker import fit_model
from scripts import compare_genbutsu as cg
from scripts import diagnose_monzen as dm

SCHEMA = "lisjong-learning-semantic-bc-comparison-v1"
_SHA256 = re.compile(r"[0-9a-f]{64}")
MODELS = ("c0", "c2")
POLICIES = ("teacher", "c0", "c2")
PASS = "propose_one_player_and_data_plan"
HOLD = "hold_semantic_v1_no_logo_gain"


@dataclass(frozen=True)
class Expected:
    """Fixed before any reconstruction: the completed #17 diagnosis and its G rows."""

    monzen_result: str = (
        "0501505974129505d2f2235b5cb360df5708513c1c100168d35fd356af0f45d2"
    )
    monzen_config: str = (
        "abc92b640b19d0fcea68fd93b0458a517630f8aaabe2e96ed5091ab2cd47f7c4"
    )
    monzen_recommendation: str = "design_same_g_bc_comparison_on_train"
    g_rows: int = 1325
    g_rows_by_game: tuple[int, ...] = (177, 188, 167, 114, 209, 180, 36, 254)
    semantic_version: str = SEMANTIC_VERSION
    columns: tuple[str, ...] = COLUMNS


@dataclass(frozen=True)
class Limits:
    """Field names match `adapters.run._Meter`. #17 took about 178 s (170 s of it the
    parent replay, absent here) and 345 MiB; C2 columns cost about 13 ms a decision."""

    max_run_seconds: float = 900
    max_host_rss_bytes: int = 2 << 30
    score_timeout_seconds: float = 5
    features_timeout_seconds: float = 60
    max_features_output_bytes: int = 16 << 20
    max_output_bytes: int = 1 << 20  # result.json alone
    max_run_bytes: int = 16 << 20  # the output directory, LOGO temporaries included
    min_free_disk_bytes: int = 1 << 30
    fit_timeout_seconds: float = 60
    fit_cpu_seconds: int = 60
    fit_memory_bytes: int = 1 << 30


@dataclass(frozen=True)
class Rule:
    """B1-B4 of plan v0/v1. Exploratory recommendations, not statistical tests."""

    # An improvement is C2 < C0 - margin (row losses summed with math.fsum, f64).
    margin: float = 1e-12
    folds: int = 8
    min_improved_folds: int = 6


@dataclass(frozen=True)
class Config:
    monzen: dm.Config = field(default_factory=lambda: dm.CONFIG)
    expected: Expected = field(default_factory=Expected)
    limits: Limits = field(default_factory=Limits)
    rule: Rule = field(default_factory=Rule)

    def digest(self) -> str:
        return _json_digest(asdict(self))


CONFIG = Config()
UNVERIFIED = (
    "teacher agreement and cross-entropy are not playing strength",
    "LOGO folds share most training rows: fold differences are not independent",
    "the eight TRAIN games were already used by #1, #12, #15 and #17 (not fresh data)",
    "the full-TRAIN models are descriptive; keeping them is not an adoption",
    "C2 is a one-step view: multi-step shape, hand plans and wait quality are absent",
    "unseen counts are not the true wall",
    "compute cost and convergence of C2 on new data are not measured here",
)


@dataclass(frozen=True)
class GRow:
    game: int
    bot: int
    haipai: str
    ordinal: int
    label: int
    legal: tuple[int, ...]
    c0: bytes  # the saved `T1` row
    c2: bytes  # its `T3` extension
    columns: dict  # action ID -> the eleven C2 columns


def _mean(values) -> float | None:
    values = list(values)
    return math.fsum(values) / len(values) if values else None


def _lse(values) -> float:
    values = list(values)
    top = max(values)
    return top + math.log(math.fsum(math.exp(v - top) for v in values))


def kind_loss(scores: dict[int, float], label: int) -> float:
    """-log of the softmax mass on the teacher's base kind (red, tsumogiri merged)."""
    kind = dm._kind(label)
    same = [v for a, v in scores.items() if dm._kind(a) == kind]
    return _lse(scores.values()) - _lse(same)


def ordinal_bin(ordinal: int) -> str:
    return "1-3" if ordinal <= 3 else "4-6" if ordinal <= 6 else "7-9"


@dataclass(frozen=True)
class Prediction:
    choice: int
    loss: float
    kind_loss: float
    scores: dict


def predict(line: bytes, row: GRow) -> Prediction:
    choice, scores = parse_scores(line, row.legal)
    return Prediction(
        choice, cg._loss(scores, row.label), kind_loss(scores, row.label), scores
    )


def summary(rows: list[GRow], preds: dict[str, list[Prediction]], idx) -> dict:
    """Rows, mean action / kind cross-entropy, exact and kind agreement per model."""
    idx = list(idx)
    out = {"rows": len(idx)}
    for m in MODELS:
        p = preds[m]
        out[m] = {
            "loss": _mean(p[i].loss for i in idx),
            "kind_loss": _mean(p[i].kind_loss for i in idx),
            "agreement": sum(p[i].choice == rows[i].label for i in idx),
            "kind_agreement": sum(
                dm._kind(p[i].choice) == dm._kind(rows[i].label) for i in idx
            ),
        }
    return out


def _grouped(rows, preds, key) -> dict:
    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[str(key(r))].append(i)
    return {k: summary(rows, preds, groups[k]) for k in sorted(groups)}


def judge(folds: list[dict], pooled: dict, rule: Rule) -> dict:
    """B1-B4 (B0 is the completed run). Empty denominators never pass."""
    m = rule.margin
    c0, c2 = pooled["c0"], pooled["c2"]
    b1 = pooled["rows"] > 0 and c2["loss"] < c0["loss"] - m
    diffs = [f["c2"]["loss"] - f["c0"]["loss"] for f in folds if f["heldout_rows"]]
    game_mean = _mean(diffs)
    b2 = len(diffs) == rule.folds and game_mean < -m
    improved = sum(f["improved"] for f in folds)
    b3 = len(folds) == rule.folds and improved >= rule.min_improved_folds
    b4 = pooled["rows"] > 0 and c2["kind_agreement"] >= c0["kind_agreement"]
    met = b1 and b2 and b3 and b4
    return {
        "B0_all_fits_converged": True,
        "B1_pooled_loss": {"c0": c0["loss"], "c2": c2["loss"], "met": b1},
        "B2_game_mean_loss_difference": {
            "folds": len(diffs),
            "c2_minus_c0": game_mean,
            "met": b2,
        },
        "B3_improved_folds": {
            "improved": improved,
            "of": len(folds),
            "required": rule.min_improved_folds,
            "met": b3,
        },
        "B4_kind_agreement": {
            "c0": c0["kind_agreement"],
            "c2": c2["kind_agreement"],
            "met": b4,
        },
        "met": met,
        "recommendation": PASS if met else HOLD,
    }


def collisions(rows, vectors, preds) -> dict:
    """Candidates sharing the teacher's vector (C0: local 8; C2: local 8 + 11)."""
    out = {}
    for m in MODELS:
        k_above_1 = unreachable = tie = 0
        ln_k = []
        for i, r in enumerate(rows):
            vec = vectors[i]
            if m == "c2":
                vec = {a: x + r.columns[a] for a, x in vec.items()}
            c = dm.collision(vec, r.label, preds[m][i].scores)
            k_above_1 += c.k > 1
            unreachable += c.unreachable
            tie += c.v1_tie
            ln_k.append(math.log(c.k))
        out[m] = {
            "k_above_1": k_above_1,
            "teacher_unreachable": unreachable,
            "argmax_tie": tie,
            "mean_ln_k_lower_bound": _mean(ln_k),
        }
    return out


_COL = {name: j for j, name in enumerate(COLUMNS)}


def tradeoff(rows, preds) -> dict:
    """Teacher, C0 and C2 on the same rows (no parent): speed against value.

    Minimum-shanten candidates have `shanten_gap` 0; among them the visible-ukeire
    maxima have `ukeire_gap` 0. `distinguishable`: some minimum-shanten candidate has
    a positive `ukeire_gap`; there the gap of a minimum-shanten choice is summed.
    `*_on_distinguishable` use each policy's own denominator (the rows where it chose
    minimum shanten). The paired comparison is `*_on_common`: distinguishable rows
    where the teacher, C0 and C2 all chose minimum shanten (one shared denominator;
    rates are undefined when it is 0).
    `value_at_stake`: at least one maximum-ukeire candidate discards a yakuhai pair
    (`yakuhai_pair_break`) or an indicated dora (`discard_dora` > 0); there a choice
    keeps value if it does neither. It does not mean every fastest discard loses
    value, nor that speed and value always conflict; red fives and settled han are
    not counted.
    """
    sg, ug = _COL["shanten_gap"], _COL["ukeire_gap"]
    pb, dd = _COL["yakuhai_pair_break"], _COL["discard_dora"]
    out = {
        "rows": len(rows),
        "distinguishable_rows": 0,
        "value_at_stake_rows": 0,
        "min_shanten": dict.fromkeys(POLICIES, 0),
        "min_shanten_on_distinguishable": dict.fromkeys(POLICIES, 0),
        "max_ukeire_on_distinguishable": dict.fromkeys(POLICIES, 0),
        "keeps_value_on_value_at_stake": dict.fromkeys(POLICIES, 0),
        "common_rows": 0,
        "max_ukeire_on_common": dict.fromkeys(POLICIES, 0),
    }
    gaps = {p: [] for p in POLICIES}
    common_gaps = {p: [] for p in POLICIES}
    for i, r in enumerate(rows):
        cols = r.columns
        mins = [a for a in r.legal if cols[a][sg] == 0]
        top = [a for a in mins if cols[a][ug] == 0]
        distinguishable = any(cols[a][ug] > 0 for a in mins)
        at_stake = any(cols[a][pb] == 1 or cols[a][dd] > 0 for a in top)
        out["distinguishable_rows"] += distinguishable
        out["value_at_stake_rows"] += at_stake
        choices = {"teacher": r.label, **{m: preds[m][i].choice for m in MODELS}}
        for p, a in choices.items():
            out["min_shanten"][p] += cols[a][sg] == 0
            if distinguishable and cols[a][sg] == 0:
                out["min_shanten_on_distinguishable"][p] += 1
                out["max_ukeire_on_distinguishable"][p] += a in top
                gaps[p].append(cols[a][ug])
            if at_stake:
                out["keeps_value_on_value_at_stake"][p] += (
                    cols[a][pb] == 0 and cols[a][dd] == 0
                )
        if distinguishable and all(cols[a][sg] == 0 for a in choices.values()):
            out["common_rows"] += 1
            for p, a in choices.items():
                out["max_ukeire_on_common"][p] += a in top
                common_gaps[p].append(cols[a][ug])
    out["ukeire_gap_sum_on_distinguishable"] = {p: math.fsum(gaps[p]) for p in gaps}
    n = out["common_rows"]
    out["ukeire_gap_sum_on_common"] = {p: math.fsum(v) for p, v in common_gaps.items()}
    out["max_ukeire_rate_on_common"] = {
        p: (v / n if n else None) for p, v in out["max_ukeire_on_common"].items()
    }
    return out


def _check_monzen(path: Path, config: Config) -> dict:
    exp = config.expected
    if _file_digest(path) != exp.monzen_result:
        raise Stop("#17 diagnosis result differs from the recorded one")
    saved = json.loads(path.read_bytes(), object_pairs_hook=_strict)
    by_game = saved["g"]["by_game"]
    if (
        saved.get("schema") != dm.SCHEMA
        or saved.get("status") != "completed"
        or saved["config"]["sha256"] != exp.monzen_config
        or config.monzen.digest() != exp.monzen_config
        or saved["g"]["overall"]["rows"] != exp.g_rows
        or [by_game[k]["rows"] for k in sorted(by_game, key=int)]
        != list(exp.g_rows_by_game)
        or saved["judgment"]["recommendation"] != exp.monzen_recommendation
        or saved["validation"] != {"opened": False}
    ):
        raise Stop("not the completed #17 diagnosis with the fixed G rows")
    if (SEMANTIC_VERSION, COLUMNS) != (exp.semantic_version, exp.columns):
        raise Stop("semantic feature version differs")
    return saved


def _weights(model: bytes) -> list[float]:
    return [float(v) for v in model.split()[1:]]


def compare(
    run_dir: Path,
    compare_dir: Path,
    monzen_dir: Path,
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
    run_dir, compare_dir, monzen_dir, raw_dir, out = (
        Path(p).resolve() for p in (run_dir, compare_dir, monzen_dir, raw_dir, out)
    )
    _check_output(out)
    if shutil.disk_usage(out.parent).free < limits.min_free_disk_bytes:
        raise Stop("free disk below the limit")
    meter = _Meter(limits)
    check = meter.check

    def disk():
        meter.check()
        if cg._run_bytes(out) > limits.max_run_bytes:
            raise Stop("output directory exceeds the disk limit")

    with meter.stage("preflight"):
        if type(worker_sha256) is not str or not _SHA256.fullmatch(worker_sha256):
            raise Stop("the new worker's SHA-256 must be fixed in advance")
        if _file_digest(worker[0]) != worker_sha256:
            raise Stop("new worker differs from the fixed identity")
        code = _provenance(worker, require_clean=fixed)
        checked, environment, saved_15 = dm._identity_of(
            config.monzen, run_dir, old_worker, materialization, compare_dir
        )
        record = checked["record"]
        if fixed != (record["data_kind"] == "riichilab"):
            raise Stop("real data only with the fixed config")
        _check_monzen(monzen_dir / "result.json", config)
        _, games = load_manifest((run_dir / "manifest.json").read_bytes(), PLAN)
        inputs = {
            "run.json": run_dir / "run.json",
            **{n: run_dir / n for n in ("manifest.json", "train.rows", "model.txt")},
            "compare_result": compare_dir / "result.json",
            "model.v2.txt": compare_dir / "model.v2.txt",
            "monzen_result": monzen_dir / "result.json",
            "old_worker": Path(old_worker[0]),
            "new_worker": Path(worker[0]),
        }
        before = {k: _file_digest(p) for k, p in inputs.items()}
    out.mkdir()
    exp = config.expected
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
            "compare_result_sha256": config.monzen.expected.compare_result,
            "model_v2_sha256": config.monzen.expected.model_v2,
            "lisjong_tree_sha256": config.monzen.expected.lisjong_tree,
            "monzen_result_sha256": exp.monzen_result,
            "old_worker_sha256": checked["identity"]["worker_sha256"],
            "new_worker_sha256": worker_sha256,
            "gate_version": dm.GATE_VERSION,
            "semantic_version": SEMANTIC_VERSION,
            "models": {
                "c0": C0.model.decode().strip(),
                "c2": C2.model.decode().strip(),
            },
        },
        "unverified": list(UNVERIFIED),
        "validation": {"opened": False},
    }
    try:
        by_id = {g.game_id: g for g in games}
        entries = {g["game_id"]: g for g in record["games"]}
        train_games = checked["train_games"]
        if len(train_games) != rule.folds:
            raise Stop("TRAIN game count differs from the fold count")
        train_rows = (run_dir / "train.rows").read_bytes().splitlines(keepends=True)
        model_v1 = (run_dir / "model.txt").read_bytes()
        model_v2 = (compare_dir / "model.v2.txt").read_bytes()

        # ---- phase 0: identity and reproduction (TRAIN only) ----
        with meter.stage("reconstruct_train"):
            train, result["reconstruction"], observed = dm._reconstruct(
                train_games,
                train_rows,
                entries,
                by_id,
                raw_dir,
                materialize_game,
                check,
            )
        with meter.stage("reproduce"):
            dm.reproduce(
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

        # ---- phase 1: the G rows of #17 and their C2 extension ----
        with meter.stage("gate"):
            scan = dm.scan_gate(train_games, observed, train, check)
        observed.clear()
        per_game = [0] * len(train_games)
        for _, key, _ in scan.items:
            per_game[key[0]] += 1
        if len(scan.items) != exp.g_rows or tuple(per_game) != exp.g_rows_by_game:
            raise Stop("G rows differ from #17")
        # Canonical order: the saved TRAIN row order, for every fit and every sum.
        order = [i for i, _, _ in scan.items]
        if any(a >= b for a, b in pairwise(order)):
            raise Stop("G rows are not in saved row order")
        rows: list[GRow] = []
        with meter.stage("semantic_rows"):
            for i, key, ordinal in scan.items:
                check()
                r = train[i]
                d = r.context
                actions = {_action(a): a for a in d.legal_actions}
                c2 = training_row_v3(d, actions[r.label])
                if project_v1(c2) != r.v1:
                    raise Stop("a C2 row does not extend its saved TRAIN row")
                label, _, legal, columns = split_row_v3(c2)
                if label != r.label or legal != sorted(r.legal):
                    raise Stop("C2 label or candidates differ from the saved row")
                hand = scan.hands[key]
                rows.append(
                    GRow(
                        game=key[0],
                        bot=hand.bot,
                        haipai=dm._haipai_bin(hand.haipai),
                        ordinal=ordinal,
                        label=r.label,
                        legal=tuple(legal),
                        c0=r.v1,
                        c2=c2,
                        columns=dict(zip(legal, columns, strict=True)),
                    )
                )
        with meter.stage("features"):
            vectors = dm.feature_vectors(
                worker, [split_row(r.c0)[1] for r in rows], limits
            )

        # ---- phase 2: 18 fits (8 LOGO folds x 2, full TRAIN x 2) ----
        fit_args = {
            "timeout": limits.fit_timeout_seconds,
            "cpu_seconds": limits.fit_cpu_seconds,
            "memory_bytes": limits.fit_memory_bytes,
        }
        versions = {"c0": C0, "c2": C2}
        requests = {
            "c0": [split_row(r.c0)[1] for r in rows],
            "c2": [split_row_v3(r.c2)[1] for r in rows],
        }
        fits = []

        def fit(name, chosen, path):
            data = [getattr(rows[i], name) for i in chosen]
            stats, usage = {}, {}
            model = fit_model(
                worker,
                data,
                path,
                usage=usage,
                version=versions[name],
                stats=stats,
                **fit_args,
            )
            disk()
            fits.append(stats)
            return model, {
                "fit_rows": len(data),
                "fit_rows_sha256": sha256(b"".join(data)).hexdigest(),
                "model_sha256": sha256(model).hexdigest(),
                **stats,
                "usage": usage,
            }

        def scored(name, model, chosen):
            lines, usage = cg.responses(
                worker, model, [requests[name][i] for i in chosen], limits, check
            )
            return [predict(line, rows[i]) for line, i in zip(lines, chosen)], usage

        held_preds = {m: [None] * len(rows) for m in MODELS}
        folds = []
        with (
            meter.stage("logo"),
            tempfile.TemporaryDirectory(dir=out, prefix="logo-") as tmp,
        ):
            for index, gid, _ in train_games:
                held = [i for i, r in enumerate(rows) if r.game == index]
                rest = [i for i, r in enumerate(rows) if r.game != index]
                fold = {"index": index, "game_id": gid, "heldout_rows": len(held)}
                for name in MODELS:
                    model, doc = fit(name, rest, Path(tmp, f"{index}.{name}"))
                    preds, doc["score_usage"] = scored(name, model, held)
                    for i, p in zip(held, preds):
                        held_preds[name][i] = p
                    fold[f"{name}_fit"] = doc
                s = summary(rows, held_preds, held)
                fold |= {m: s[m] for m in MODELS}
                fold["improved"] = bool(held) and (
                    s["c2"]["loss"] < s["c0"]["loss"] - rule.margin
                )
                folds.append(fold)
        if any(p is None for m in MODELS for p in held_preds[m]):
            raise Stop("a G row was never held out")
        with meter.stage("fit_full"):
            full = {}
            for name in MODELS:
                model, doc = fit(name, range(len(rows)), out / f"model.{name}.txt")
                full[name] = {
                    **doc,
                    "weights": _weights(model),
                    "artifact": cg._artifact(out, f"model.{name}.txt"),
                }
            full["c2"]["semantic_weights"] = dict(
                zip(COLUMNS, full["c2"]["weights"][8:], strict=True)
            )
        if len(fits) != 2 * rule.folds + 2:
            raise Stop("not exactly the planned fits")

        # ---- phase 3: gates and diagnostics ----
        with meter.stage("summarize"):
            everything = range(len(rows))
            pooled = summary(rows, held_preds, everything)
            result["logo"] = {"folds": folds, "pooled": pooled}
            result["full_train"] = full
            result["fits"] = {
                "count": len(fits),
                "max_iterations": max(f["iterations"] for f in fits),
                "max_backtracks": max(f["backtracks"] for f in fits),
                "max_gradient": max(f["max_gradient"] for f in fits),
            }
            result["diagnostics"] = {
                "uniform_cross_entropy": _mean(math.log(len(r.legal)) for r in rows),
                "by_own_discard_ordinal": _grouped(
                    rows, held_preds, lambda r: ordinal_bin(r.ordinal)
                ),
                "by_haipai_shanten": _grouped(rows, held_preds, lambda r: r.haipai),
                "by_teacher": _grouped(rows, held_preds, lambda r: r.bot),
                "collisions": collisions(rows, vectors, held_preds),
                "tradeoff": tradeoff(rows, held_preds),
            }
            result["judgment"] = judge(folds, pooled, rule)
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
    parser.add_argument("monzen_dir", type=Path)
    parser.add_argument("raw_dir", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--worker", required=True)
    parser.add_argument("--worker-sha256", required=True)
    parser.add_argument("--old-worker", required=True)
    args = parser.parse_args(argv)
    result = compare(
        args.run_dir,
        args.compare_dir,
        args.monzen_dir,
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
