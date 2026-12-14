"""Issue #25 S2 data: converted manifest, fixed split, nested subsets and G rows.

The raw logs stay with lisjong #399 (Pilot of 176 games); Learning holds only a converted
manifest. Only the 200 `selected_for` seats are read. See docs/s2-teacher-volume.md.
"""

import json
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path

from lisjong.policy_contract import Seat

from adapters.discard_policy import C3
from adapters.games import Game, _collect
from adapters.monzen_gate import evaluate
from adapters.run import (
    NEW_LICENSE_CUTOFF,
    PLAN,
    RIICHILAB_SOURCE,
    Stop,
    _strict,
    _time,
    require_content,
)
from adapters.semantic_features import project_v1
from adapters.tanyao_features import project_c2, split_row_v4, training_row_v4
from scripts.initial10 import events_for

MANIFEST_SCHEMA = "lisjong-learning-s2-source-manifest-v1"
PARENT_SCHEMA = "issue-399-strong-bot-pilot/1"
PARENT_LICENSE = "CC BY 4.0 (games that finished at or after 2026-12-13 00:00 UTC)"
CHANGES = (
    "target seats only; decisions inside gate G-v1 converted to feature rows;"
    " raw logs unmodified and not copied"
)
_UUID = re.compile(r"[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
TRAIN, SELECT = "train", "select"

# A whole game is excluded, with its reason, for what the replay cannot reconstruct.
# Every other unsupported reason contradicts the record or a boundary and stops the run;
# an event the engine itself rejects is one of them, since it may be an illegal action.
EXCLUDABLE_GAME = frozenset(
    {
        "triple_ron_draw_without_individual_hora",
        "unsupported_ankan_response",
        "ambiguous_action_attribution",
        "decision_opportunity_without_action",
        "policy_input_materialization_failed",
        "unresolved_decision_at_end_of_record",
        "replay_decision_alignment_failed",
        "multi_ron_pre_response_mismatch",
        "chankan_replay_public_prefix_mismatch",
    }
)
# Unresolved single decisions: a pass is never a G decision; the second set loses a
# decision that may be in G, so its whole game is excluded. Anything else stops.
TOLERATED_ROW = frozenset({"ambiguous_pass_after_competing_claim"})
EXCLUDABLE_ROW = frozenset(
    {
        "drawn_tile_discard_slots_restricted_under_collapsed_tile_identity",
        "first_turn_dependent_legal_action_not_reconstructed_by_replay_seam",
        "discard_actions_exceed_hand_slots",
        "meld_provenance_mismatch",
        "call_target_provenance_mismatch",
        "feature_materialization_failed",
    }
)


@dataclass(frozen=True)
class DataPlan:
    """Fixed before any log is read (Issue #24 plan v1, its review, Issue #25)."""

    parent_manifest: str = (
        "155457e81de05a1fa936bd3adf7b1fa6b2e57156847e4fbe272ecc7d6ea675ac"
    )
    games: int = 176
    teachers: tuple[tuple[int, str], ...] = (
        (245, "nanomena"),
        (357, "KoutaChan"),
        (358, "KoutaChan"),
        (552, "nanomena"),
    )
    seats_per_teacher: int = 50
    # A renamed non-target bot (758); the join is by UUID, seat and bot ID.
    allowed_problems: tuple[tuple[str, ...], ...] = ((), ("names",))
    split_salt: str = "lisjong-learning-24-s2-v1"
    train_games: int = 140
    train_digest: str = (
        "1044fe4048faa25d5e433ac80dc625427a872b8b3471a51086d210294480bdc1"
    )
    select_digest: str = (
        "f4d33a7297e971e189d04f6633c7872b1c410a09c7de6a67c1bd2507f46f4c03"
    )
    train_seats: int = 161
    select_seats: int = 39
    order_salt: str = "lisjong-learning-24-s2-order-"  # followed by k
    orders: int = 5
    m1_rows: int = 1325
    half_games: int = 70
    max_unsupported: int = 8
    # Systematic loss: more of one teacher's seats than this stops the run.
    max_lost_seats_per_teacher: int = 5
    min_train_rows: int = 5000
    min_select_rows: int = 800
    min_train_teacher_rows: int = 500
    min_select_teacher_rows: int = 100


def salted(salt: str, game_id: str) -> bytes:
    return sha256(salt.encode() + b"\0" + game_id.encode()).digest()


def id_digest(ids) -> str:
    """UUIDs in the given order, joined by newlines."""
    return sha256("\n".join(ids).encode()).hexdigest()


def split_ids(ids, plan: DataPlan) -> tuple[list[str], list[str]]:
    """TRAIN and SELECT in split order. Whole games: every seat of a table stays together."""
    order = sorted(ids, key=lambda g: salted(plan.split_salt, g))
    return order[: plan.train_games], order[plan.train_games :]


def _utc(value: str) -> datetime:
    moment = datetime.fromisoformat(value)
    if moment.utcoffset() is None or moment.utcoffset().total_seconds():
        raise Stop("acquisition time is not UTC")
    return moment


def convert_manifest(data: bytes, plan: DataPlan) -> dict:
    """The Learning manifest of the #399 Pilot: target seats, provenance and split."""
    parent = sha256(data).hexdigest()
    if parent != plan.parent_manifest:
        raise Stop("the #399 manifest differs from the fixed one")
    m = json.loads(data, object_pairs_hook=_strict)
    if (m.get("schema"), m.get("license"), m.get("license_url")) != (
        PARENT_SCHEMA,
        PARENT_LICENSE,
        RIICHILAB_SOURCE["license_url"],
    ) or RIICHILAB_SOURCE["url"] not in m.get("attribution", ""):
        raise Stop("unexpected source, license or attribution")
    bots = dict(plan.teachers)
    cutoff = _time(NEW_LICENSE_CUTOFF)
    entries, seats, hashes = {}, Counter(), set()
    for g in m["games"]:
        gid, log = g["game_id"], g["log"]
        if not _UUID.fullmatch(gid) or gid in entries:
            raise Stop("invalid or duplicate game ID")
        ended = datetime.strptime(g["played_at_utc_end"], "%Y-%m-%d %H:%M:%S")
        ended = ended.replace(tzinfo=UTC)
        if not cutoff <= ended <= _utc(log["retrieved_at"]):
            raise Stop("game end is outside the license window")
        if (
            log["url"]
            != (f"https://logs.riichi.dev/mjai-logs/{ended:%Y/%m/%d}/{gid}.jsonl.gz")
            or log["path"] != f"raw/games/{gid}.jsonl.gz"
        ):
            raise Stop("log location differs from the game")
        if not _SHA256.fullmatch(log["sha256"]) or log["sha256"] in hashes:
            raise Stop("invalid or duplicate log digest")
        hashes.add(log["sha256"])
        if (
            tuple(g["problems"]) not in plan.allowed_problems
            or g["validation"]["lifecycle_valid"] is not True
        ):
            raise Stop("a game has an unexpected recorded problem")
        table = {s["seat"]: s for s in g["seats"]}
        if sorted(table) != [0, 1, 2, 3] or len(g["seats"]) != 4:
            raise Stop("a game does not have four seats")
        teachers = []
        for s in g["selected_for"]:
            seat, bot = s["seat"], s["bot_id"]
            at = table.get(seat)
            if (
                bot not in bots
                or at is None
                or at["bot_id"] != bot
                or at["owner_name"] != bots[bot]
                or at["is_disconnected"] is not False
                or at["is_penalized"] is not False
            ):
                raise Stop("a selected seat is not the fixed teacher")
            teachers.append([seat, bot])
        if not teachers or len({s for s, _ in teachers}) != len(teachers):
            raise Stop("a game has no teacher or a repeated seat")
        seats.update(bot for _, bot in teachers)
        entries[gid] = {
            "game_id": gid,
            "ended_at": f"{ended:%Y-%m-%dT%H:%M:%SZ}",
            "acquired_at": log["retrieved_at"],
            "source_url": log["url"],
            "bytes": log["bytes"],
            "content_sha256": log["sha256"],
            "teachers": sorted(teachers),
        }
    if len(entries) != plan.games or dict(seats) != dict.fromkeys(
        bots, plan.seats_per_teacher
    ):
        raise Stop("game or teacher seat count differs from the plan")
    train, select = split_ids(entries, plan)
    counts = [sum(len(entries[g]["teachers"]) for g in ids) for ids in (train, select)]
    if (id_digest(train), id_digest(select)) != (
        plan.train_digest,
        plan.select_digest,
    ) or counts != [plan.train_seats, plan.select_seats]:
        raise Stop("split differs from the fixed one")
    return {
        "schema": MANIFEST_SCHEMA,
        "parent": {"schema": PARENT_SCHEMA, "sha256": parent, "owner": "lisjong #399"},
        "source": {
            **RIICHILAB_SOURCE,
            "attribution": m["attribution"],
            "changes": CHANGES,
        },
        "teachers": [
            {"bot_id": b, "operator": o, "bot_version": "unknown"}
            for b, o in plan.teachers
        ],
        "use": "development; every game was already analysed in lisjong #399",
        "split": {
            "salt": plan.split_salt,
            "train_digest": plan.train_digest,
            "select_digest": plan.select_digest,
        },
        "games": [
            {**entries[g], "split": name}
            for name, ids in ((TRAIN, train), (SELECT, select))
            for g in ids
        ],
    }


def game_of(entry: dict) -> Game:
    return Game(
        entry["game_id"],
        entry["content_sha256"],
        tuple((Seat(s), bot) for s, bot in entry["teachers"]),
    )


@dataclass(frozen=True)
class GRow:
    """One G decision. `row` is its `T4` row; the rest is for counts and reports only."""

    game_id: str
    seat: int
    bot: int
    ordinal: int
    row: bytes
    label: int = field(init=False, repr=False)
    request: bytes = field(init=False, repr=False)
    legal: tuple = field(init=False, repr=False)
    columns: dict = field(init=False, repr=False)

    def __post_init__(self):
        label, request, legal, columns = split_row_v4(self.row)
        for name, value in (
            ("label", label),
            ("request", request),
            ("legal", tuple(legal)),
            ("columns", dict(zip(legal, columns, strict=True))),
        ):
            object.__setattr__(self, name, value)

    @property
    def c2(self) -> bytes:
        return project_c2(self.row)

    @property
    def c1(self) -> bytes:
        return project_v1(self.c2)

    def index(self) -> dict:
        return {
            "game_id": self.game_id,
            "seat": self.seat,
            "bot": self.bot,
            "ordinal": self.ordinal,
        }


class Unsupported(Exception):
    """This whole game cannot be reconstructed; `reason` is the replay's own word."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def _support(result) -> None:
    if result.supported is not True:
        reason = getattr(result.unsupported_reason, "value", None)
        if reason in EXCLUDABLE_GAME:
            raise Unsupported(reason)
        raise Stop(f"the record contradicts the replay: {reason}")
    reasons = {r for r, n in result.unresolved_reasons if n}
    fatal = reasons - TOLERATED_ROW - EXCLUDABLE_ROW
    if fatal:
        raise Stop(f"a decision contradicts its legal set: {sorted(fatal)[0]}")
    lost = sorted(reasons & EXCLUDABLE_ROW)
    if lost:
        raise Unsupported(f"unresolved:{lost[0]}")


def reconstruct(game: Game, raw: Path, materialize: Callable, check: Callable):
    """One game through `_collect`: (G rows, every `T1` row, counts). All or nothing.

    Raises `Unsupported` for an excludable game and anything else for a stop. Rows are
    built only after the whole game succeeded.
    """
    check()
    events = events_for(game.game_id, require_content(game, raw.read_bytes()))
    seen = []

    def replay(g, observe):
        def capture(obs):
            observe(obs)  # `_collect` checks identity first
            seen.append((obs.decision, obs.teacher_action, obs.bot_id))

        result = materialize(
            events,
            game_id=g.game_id,
            target_seats=dict(g.teachers),
            game_mode=PLAN.game_mode,
            decision_observer=capture,
        )
        _support(result)
        return result

    examples, summary = _collect(game, replay, "s2")
    local = {e.ordinal: e.row for e in examples}
    rows = []
    for n, (d, teacher, bot) in enumerate(seen):
        check()
        gate = evaluate(d)
        if not gate.in_g:
            continue
        if len(d.input.round.dora_indicators) != 1:
            raise Stop("a G decision without exactly one dora indicator")
        row = GRow(
            game_id=game.game_id,
            seat=int(d.input.self_seat),
            bot=bot,
            ordinal=gate.turn.own_discard_ordinal,
            row=training_row_v4(d, teacher),
        )
        if row.c1 != local.get(n):
            raise Stop("a G row does not extend its ordinary discard row")
        rows.append(row)
    return (
        rows,
        [e.row for e in examples],
        {
            "decisions": summary.decisions,
            "forced": summary.forced,
            "ordinary_discards": summary.model_rows,
            "g_rows": len(rows),
            "unresolved": [list(u) for u in summary.unresolved],
        },
    )


def collect(manifest: dict, raw_dir: Path, materialize, plan: DataPlan, check):
    """Every game once, in manifest order: rows per split and one record per game."""
    rows = {TRAIN: [], SELECT: []}
    records, excluded, lost = [], 0, Counter()
    for entry in manifest["games"]:
        game = game_of(entry)
        record = {k: entry[k] for k in ("game_id", "split", "teachers", "ended_at")}
        try:
            got, _, counts = reconstruct(
                game, raw_dir / f"{game.game_id}.jsonl.gz", materialize, check
            )
        except Unsupported as error:
            record |= {"supported": False, "reason": error.reason, "g_rows": 0}
            excluded += 1
            lost.update(bot for _, bot in entry["teachers"])
            if excluded > plan.max_unsupported:
                raise Stop("too many unsupported games") from None
            if max(lost.values()) > plan.max_lost_seats_per_teacher:
                raise Stop("unsupported games concentrate on one teacher") from None
        else:
            record |= {"supported": True, "reason": None, **counts}
            rows[entry["split"]].extend(got)
        records.append(record)
    return rows, records


def support(rows: dict, plan: DataPlan) -> dict:
    """The fixed row floors, checked before any fit."""
    out = {}
    for name, floor, teacher_floor in (
        (TRAIN, plan.min_train_rows, plan.min_train_teacher_rows),
        (SELECT, plan.min_select_rows, plan.min_select_teacher_rows),
    ):
        by_bot = Counter(r.bot for r in rows[name])
        out[name] = {
            "rows": len(rows[name]),
            "by_teacher": {str(b): by_bot[b] for b, _ in plan.teachers},
        }
        if len(rows[name]) < floor or any(
            by_bot[b] < max(teacher_floor, 1) for b, _ in plan.teachers
        ):
            raise Stop(f"too few G rows in {name}: {out[name]}")
    return out


def subsets(records: list, plan: DataPlan) -> dict[str, dict]:
    """M1 and M1h game sets per order k: prefixes of the valid TRAIN games.

    M1 stops at the first game reaching `m1_rows` G rows; M1h is the first `half_games`.
    Both must be strictly nested inside M2 and no two M1 or M1h sets may be equal.
    """
    valid = {r["game_id"]: r["g_rows"] for r in records if _valid_train(r)}
    if len(valid) <= plan.half_games:
        raise Stop("not more valid TRAIN games than the half subset")
    out = {}
    for k in range(1, plan.orders + 1):
        order = sorted(valid, key=lambda g: salted(f"{plan.order_salt}{k}", g))
        total = count = 0
        for count, gid in enumerate(order, 1):  # noqa: B007
            total += valid[gid]
            if total >= plan.m1_rows:
                break
        if total < plan.m1_rows or count >= plan.half_games:
            raise Stop("M1 does not stay strictly inside M1h")
        half = order[: plan.half_games]
        half_rows = sum(valid[g] for g in half)
        if not total < half_rows < sum(valid.values()):
            raise Stop("a subset adds no G row")
        out[str(k)] = {
            "m1": {"games": order[:count], "rows": total},
            "m1h": {"games": half, "rows": half_rows},
        }
    for name in ("m1", "m1h"):
        if len({frozenset(s[name]["games"]) for s in out.values()}) != plan.orders:
            raise Stop("two orders give the same subset")
    return out


def _valid_train(record: dict) -> bool:
    return record["split"] == TRAIN and record["supported"]


def composition(rows: list[GRow], plan: DataPlan) -> dict:
    """Games, rows and rows per teacher and operator of one row set."""
    operators = dict(plan.teachers)
    bots = Counter(r.bot for r in rows)
    ops = Counter(operators.get(r.bot, "other") for r in rows)
    return {
        "games": len({r.game_id for r in rows}),
        "rows": len(rows),
        "by_teacher": {str(k): v for k, v in sorted(bots.items())},
        "by_operator": dict(sorted(ops.items())),
    }


def missingness(records: list, plan: DataPlan) -> dict:
    """What the exclusions removed: by split, teacher, reason and 6-hour UTC block."""
    out = {}
    for key in ("supported", "excluded"):
        chosen = [r for r in records if r["supported"] == (key == "supported")]
        out[key] = {
            "games": len(chosen),
            "by_split": dict(Counter(r["split"] for r in chosen)),
            "seats_by_teacher": {
                str(b): sum(bot == b for r in chosen for _, bot in r["teachers"])
                for b, _ in plan.teachers
            },
            "by_end_utc_6h": dict(
                sorted(Counter(_block(r["ended_at"]) for r in chosen).items())
            ),
            "by_reason": dict(Counter(r["reason"] for r in chosen if r["reason"])),
        }
    return out


def _block(ended_at: str) -> str:
    start = int(ended_at[11:13]) // 6 * 6
    return f"{ended_at[:10]} {start:02d}-{start + 6:02d}h"


def fit_rows(rows: list[GRow], games=None) -> list[GRow]:
    """Canonical order (split order, then observation) whatever the subset order was."""
    if games is None:
        return list(rows)
    wanted = set(games)
    return [r for r in rows if r.game_id in wanted]


def encoded(rows: list[GRow], version) -> list[bytes]:
    return [r.row if version is C3 else r.c2 for r in rows]
