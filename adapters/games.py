"""Prepare a small, already verified development manifest via an Arena host callback.

The host authenticates source, IDs, hash, license, version and replay before use.
This module has no raw-log reader. It owns the partition and teacher projection.
"""

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from hashlib import sha256

from lisjong.action_vocabulary import encode_action
from lisjong.policy_contract import Seat

from .discard_policy import training_row


@dataclass(frozen=True, slots=True)
class Game:
    game_id: str
    content_sha256: str
    teachers: tuple[tuple[Seat, int], ...]


@dataclass(frozen=True, slots=True)
class Example:
    game: Game
    seat: Seat
    ordinal: int  # observation order within the game, including forced decisions
    row: bytes


@dataclass(frozen=True, slots=True)
class Summary:
    """Per-game counts for the run record. Unresolved rows are counted, never imputed."""

    game: Game
    split: str
    decisions: int  # non-forced decisions the replay materialized or observed
    forced: int
    model_rows: int
    unresolved: tuple[tuple[str, int], ...]


@dataclass(frozen=True, slots=True)
class Partition:
    train: tuple[Example, ...]
    validation: tuple[Example, ...]
    summaries: tuple[Summary, ...] = ()


def _collect(game: Game, replay: Callable, split: str) -> tuple[list, Summary]:
    # An observer may be called before a *later* replay failure. Keep all rows local.
    teachers = dict(game.teachers)
    rows = []
    forced = 0
    expected = []

    def observe(obs):
        nonlocal forced
        d = obs.decision
        seat = d.input.self_seat
        if (
            obs.game_id != game.game_id
            or obs.actor_seat is not seat
            or seat not in teachers
            or type(obs.bot_id) is not int
            or teachers[seat] != obs.bot_id
            or obs.legal_action_count != len(d.legal_actions)
        ):
            raise ValueError("replay observation identity mismatch")
        row = training_row(d, obs.teacher_action)
        if len(d.legal_actions) == 1:
            forced += 1
            return
        # Compare against the host vocabulary for alignment only, never as model input.
        expected.append(
            (
                game.game_id,
                len(expected),
                int(seat),
                obs.bot_id,
                obs.decision_kind,
                len(d.legal_actions),
                encode_action(obs.teacher_action),
            )
        )
        if row is not None:
            if obs.decision_kind.value != "turn" or obs.is_riichi_declared is not False:
                raise ValueError("unexpected discard phase")
            rows.append(Example(game, seat, len(expected) - 1 + forced, row))

    result = replay(game, observe)
    if (
        result.game_id != game.game_id
        or result.supported is not True
        or result.unsupported_reason is not None
        or forced != result.forced_rows
        or len(expected) != len(result.rows)
    ):
        raise ValueError("incomplete or inconsistent game replay")
    for identity, r in zip(expected, result.rows, strict=True):
        if identity != (
            r.game_id,
            r.decision_ordinal,
            r.actor_seat,
            r.bot_id,
            r.decision_kind,
            r.legal_action_count,
            r.teacher_action_index,
        ):
            raise ValueError("replay row does not match observer")
    unresolved = tuple(result.unresolved_reasons)
    if any(
        type(reason) is not str or type(n) is not int or n < 0
        for reason, n in unresolved
    ):
        raise ValueError("invalid unresolved-row counts")
    # Arena does not emit unresolved decisions. Do not impute them.
    summary = Summary(game, split, len(expected), forced, len(rows), unresolved)
    return rows, summary


def split_order(games: Sequence[Game]) -> list[Game]:
    """`discard-split-v1`: the first games in this order are validation."""

    def key(g):
        return sha256(b"discard-split-v1\0" + g.game_id.encode("utf-8")).digest()

    return sorted(games, key=key)


def prepare_games(
    games: Sequence[Game], validation_count: int, replay: Callable
) -> Partition:
    """Freeze the whole-game split before invoking replay(game, observer) once per game."""
    if type(validation_count) is not int or not 0 < validation_count < len(games):
        raise ValueError("need both train and validation games")
    ids, hashes = set(), set()
    for g in games:
        if (
            not g.game_id
            or g.game_id.strip() != g.game_id
            or g.game_id in ids
            or not re.fullmatch("[0-9a-f]{64}", g.content_sha256)
            or g.content_sha256 in hashes
            or not g.teachers
            or len(dict(g.teachers)) != len(g.teachers)
            or any(type(s) is not Seat or type(bot) is not int for s, bot in g.teachers)
        ):
            raise ValueError("invalid or duplicate game identity")
        ids.add(g.game_id)
        hashes.add(g.content_sha256)

    ordered = split_order(games)
    validation, train, summaries = [], [], []
    for i, game in enumerate(ordered):
        split = "validation" if i < validation_count else "train"
        rows, summary = _collect(game, replay, split)
        (validation if split == "validation" else train).extend(rows)
        summaries.append(summary)
    if not train or not validation:
        raise ValueError("empty partition after projection")
    return Partition(tuple(train), tuple(validation), tuple(summaries))
