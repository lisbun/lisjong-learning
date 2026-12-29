"""T1 stage C: one hanchan of the networks, as two results: the game and its logs.

Arena plays and checks the game (`own_games` for asking again, `stable_games` against
Stable). What the networks did is another record, bound to the same conditions. Both are
returned as bytes; saving, retries and the plan are the caller's. The policy of a seat,
its name in the record and the parent inside it come from the same two things: the models
in memory and the fixed document of Stable.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass

from lisjong_arena._artifact_io import parse_json_text
from lisjong_arena.heuristic_candidate_engine_aabb.kyoku_record import (
    ROLE_CANDIDATE,
    canonical_line,
    placement_roles,
)
from lisjong_arena.heuristic_candidate_engine_aabb.protocol import (
    parse_participant,
    resolve_factory,
)
from lisjong_arena.miai_teacher import own_games, stable_games
from lisjong_arena.miai_teacher.block import ROLE_POLICY

from scripts import t1c_policy as tp

LOGS_SCHEMA = "lisjong-155-t1c-hanchan-logs-v1"
_FIELDS = {"logs", "placement", "schema", "seed", "spec_digest"}


class GameStop(RuntimeError):
    """The logs do not belong to the game."""


def own_document(digests: Mapping[str, str], stable: Mapping) -> dict:
    """The own seat as the plan names it, before any model is read."""
    given = tp.configuration(digests, tp.Wall.LIVE, stable)
    return {"configuration": given, "identity": tp.IDENTITY}


@dataclass(frozen=True)
class Seat:
    """Makes the policies of the own seats. Engines count the live wall only."""

    models: tp.Models
    stable: Mapping
    compare: bool

    def policy(self) -> tp.NetworkPolicy:
        participant = parse_participant(dict(self.stable), "stable")
        parent = resolve_factory(participant)(**participant.behavior_configuration)
        return tp.NetworkPolicy(
            self.models,
            parent,
            wall=tp.Wall.LIVE,
            parent_document=participant.to_document(),
            compare=self.compare,
        )


def replay(record, log: tp.SavedLog, seat: Seat) -> int:
    """Decide a saved seat again, in this process. Returns how many a network decided."""
    pairs = [(own.decision, own.chosen) for own in record.decisions]
    return tp.replay(pairs, log, seat.policy)


class Player:
    """Plays the hanchans of one spec. `kind` is `OwnGames` or `StableGames`."""

    def __init__(
        self,
        kind: type,
        spec,
        seat: Seat,
        *,
        wheel_path: str,
        check: Callable[[], None],
    ) -> None:
        if spec.own != canonical_line(own_document(seat.models.digests(), seat.stable)):
            raise GameStop("the plan names another model or parent")
        against_stable = type(spec) is stable_games.StableGameSpec
        if seat.compare is not against_stable:
            raise GameStop("the parent is compared against Stable, and only there")
        if against_stable and spec.stable != canonical_line(dict(seat.stable)):
            raise GameStop("the opponent is not the parent of the networks")
        self._spec, self._seat = spec, seat
        self._policies: dict[int, tp.NetworkPolicy] = {}
        self._games = kind(spec, self._policy, wheel_path=wheel_path, check=check)

    def _policy(self, index: int) -> tp.NetworkPolicy:
        if index in self._policies:
            raise GameStop("a seat was made twice")
        self._policies[index] = self._seat.policy()
        return self._policies[index]

    def play(self, placement: int, run_id: str) -> tuple[bytes, bytes]:
        """(the record of the game, the logs of its two own seats)."""
        self._policies.clear()
        game = self._games.play(placement, run_id)
        logs = [
            tp.log_document(index, policy.participant, policy.log)
            for index, policy in sorted(self._policies.items())
        ]
        document = {
            "logs": logs,
            "placement": placement,
            "schema": LOGS_SCHEMA,
            "seed": self._spec.seed,
            "spec_digest": self._spec.digest,
        }
        data = canonical_line(document).encode("utf-8")
        read_logs(data, self._spec, placement, compare=self._seat.compare)
        return game, data


def own_seats(spec, placement: int) -> list[int]:
    against_stable = type(spec) is stable_games.StableGameSpec
    role = ROLE_CANDIDATE if against_stable else ROLE_POLICY
    return [n for n, r in enumerate(placement_roles(placement)) if r == role]


def read_logs(
    data: bytes, spec, placement: int, *, compare: bool
) -> dict[int, tp.SavedLog]:
    """By seat. `spec` and `placement` come from the plan, not from the record."""
    try:
        text = data.decode("utf-8")
        document = parse_json_text(text)
    except ValueError as error:
        raise GameStop(f"the logs cannot be read: {type(error).__name__}") from None
    if (
        type(document) is not dict
        or set(document) != _FIELDS
        or canonical_line(document) != text
        or canonical_line([document[k] for k in sorted(_FIELDS - {"logs"})])
        != canonical_line([placement, LOGS_SCHEMA, spec.seed, spec.digest])
    ):
        raise GameStop("the logs of another hanchan or version")
    seats, logs = own_seats(spec, placement), document["logs"]
    if type(logs) is not list or len(logs) != len(seats):
        raise GameStop("not one log for each own seat")
    own = parse_json_text(spec.own)
    return {
        seat: tp.read_log(log, seat=seat, participant=own, compare=compare)
        for seat, log in zip(seats, logs, strict=True)
    }


def read_own(
    game: bytes, logs: bytes, spec: own_games.OwnGameSpec, placement: int, run_id: str
) -> list[tuple]:
    """[(record of an own seat, its log)], both checked, for asking and replaying."""
    found = own_games.read_own_hanchan(game, spec, placement, run_id)
    by_seat = read_logs(logs, spec, placement, compare=False)
    pairs = [(record, by_seat[record.seat]) for record in found.own_seats]
    for record, log in pairs:
        if [i["chosen"] for i in log.decisions] != [
            tp.encode_action(d.chosen) for d in record.decisions
        ]:
            raise GameStop("a log does not follow the game")
    return pairs


def read_stable(
    game: bytes,
    logs: bytes,
    spec: stable_games.StableGameSpec,
    placement: int,
    run_id: str,
) -> dict[int, tp.SavedLog]:
    """The logs, counted against what the engine applied at the same seats."""
    found = stable_games.read_stable_hanchan(game, spec, placement, run_id)
    by_seat = read_logs(logs, spec, placement, compare=True)
    for seat, log in by_seat.items():
        if len(log.decisions) != found.choices[seat]["decisions"]:
            raise GameStop("a log does not follow the game")
    return by_seat
