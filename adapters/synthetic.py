"""Synthetic games for tests and the rehearsal only. Not game records; no RNG or match seed.

Hands are a deterministic function of the fixture game ID. Each seat gets model-route
turns, one forced discard, one riichi-declared turn and one post-call discard. The
teacher prefers an isolated honor, then an isolated terminal, then tsumogiri.
"""

from dataclasses import replace
from hashlib import sha256
from types import SimpleNamespace as NS

from lisjong.action_vocabulary import encode_action
from lisjong.policy_contract import (
    DecisionContext,
    DiscardAction,
    OwnHandState,
    PlayerPublicState,
    PolicyInput,
    RiichiState,
    RoundState,
    Seat,
    Tile,
    TileCategory,
    TileType,
    Wind,
)

from .games import Game

_SUITS = (TileCategory.MANZU, TileCategory.PINZU, TileCategory.SOUZU)
TURNS = 6  # model-route turns per seat


def tile(kind: int, red: bool = False) -> Tile:
    if kind >= 27:
        return Tile(TileType(TileCategory.HONOR, kind - 26))
    return Tile(TileType(_SUITS[kind // 9], kind % 9 + 1), is_red=red)


def _kind(t: Tile) -> int:
    if t.tile_type.category is TileCategory.HONOR:
        return 26 + t.tile_type.rank
    return 9 * _SUITS.index(t.tile_type.category) + t.tile_type.rank - 1


def _stream(*parts: str):
    counter = 0
    while True:
        yield from sha256("\0".join((*parts, str(counter))).encode()).digest()
        counter += 1


def _hand(size: int, *parts: str) -> list[Tile]:
    counts, red, tiles = [0] * 34, set(), []
    for byte in _stream(*parts):
        kind = byte % 34
        if counts[kind] == 4:
            continue
        counts[kind] += 1
        five = kind in (4, 13, 22)
        is_red = five and kind not in red and byte >= 200
        red.update([kind] if is_red else [])
        tiles.append(tile(kind, is_red))
        if len(tiles) == size:
            return tiles


def discards(seat: Seat, hand: list[Tile], drawn: Tile | None) -> tuple:
    actions = []
    for t in sorted(set(hand), key=lambda x: (_kind(x), x.is_red)):
        if hand.count(t) - (t == drawn) >= 1:
            actions.append(DiscardAction(seat, t, False))
    if drawn is not None:
        actions.append(DiscardAction(seat, drawn, True))
    return tuple(actions)


def context(
    seat: Seat,
    hand: list[Tile],
    drawn: Tile | None,
    actions: tuple,
    *,
    riichi: RiichiState = RiichiState.NONE,
    opponent_score: int = 25000,
) -> DecisionContext:
    others = PlayerPublicState(opponent_score, (), (), RiichiState.NONE)
    players = tuple(
        PlayerPublicState(25000, (), (), riichi) if s == seat else others for s in Seat
    )
    state = RoundState(Wind.EAST, 1, Seat(0), 0, 0, (tile(31),), 60)
    own = OwnHandState(tuple(hand), drawn)
    return DecisionContext(PolicyInput(seat, state, players, own), actions)


def teacher(d: DecisionContext) -> DiscardAction:
    hand = d.input.own_hand.concealed_tiles
    kinds = [_kind(t) for t in hand]

    def isolated(t: Tile) -> bool:
        k = _kind(t)
        near = range(k - 2, k + 3) if k < 27 else (k,)
        return sum(kinds.count(j) for j in near if j // 9 == k // 9) == 1

    def rank(a: DiscardAction):
        k = _kind(a.tile)
        if k >= 27 and isolated(a.tile):
            return 0
        if k < 27 and k % 9 in (0, 8) and isolated(a.tile):
            return 1
        return 2 if a.tsumogiri else 3

    return min(d.legal_actions, key=lambda a: (rank(a), _kind(a.tile), a.tile.is_red))


def decisions(game_id: str, seat: Seat):
    """Yield (decision, teacher, kind, riichi_declared) in observation order."""
    for turn in range(TURNS + 3):
        if turn == TURNS + 1:  # post-call discard: no drawn tile
            hand = _hand(11, game_id, str(int(seat)), str(turn))
            d = context(seat, hand, None, discards(seat, hand, None))
            yield d, teacher(d), "post_call_discard", False
            continue
        hand = _hand(14, game_id, str(int(seat)), str(turn))
        drawn = hand[-1]
        d = context(seat, hand, drawn, discards(seat, hand, drawn))
        if turn == TURNS:  # forced: only the exact taught action is legal
            d = replace(d, legal_actions=(teacher(d),))
        if turn == TURNS + 2:
            d = context(seat, hand, drawn, d.legal_actions, riichi=RiichiState.DECLARED)
            yield d, teacher(d), "turn", True
            continue
        yield d, teacher(d), "turn", False


def games(count: int) -> tuple[Game, ...]:
    names = [f"synthetic-{i:02d}" for i in range(count)]
    return tuple(
        Game(n, sha256(n.encode()).hexdigest(), tuple((s, 900 + int(s)) for s in Seat))
        for n in names
    )


def replay(game: Game, observe):
    """Stand-in for Arena `materialize_game`: notifies, then returns the materialization."""
    rows, forced = [], 0
    for seat, bot in game.teachers:
        for d, action, kind, declared in decisions(game.game_id, seat):
            obs = NS(
                game_id=game.game_id,
                actor_seat=seat,
                bot_id=bot,
                decision=d,
                teacher_action=action,
                legal_action_count=len(d.legal_actions),
                decision_kind=NS(value=kind),
                is_riichi_declared=declared,
            )
            observe(obs)
            if len(d.legal_actions) == 1:
                forced += 1
                continue
            rows.append(
                NS(
                    game_id=game.game_id,
                    decision_ordinal=len(rows),
                    actor_seat=int(seat),
                    bot_id=bot,
                    decision_kind=obs.decision_kind,
                    legal_action_count=len(d.legal_actions),
                    teacher_action_index=encode_action(action),
                )
            )
    return NS(
        game_id=game.game_id,
        supported=True,
        unsupported_reason=None,
        forced_rows=forced,
        rows=tuple(rows),
        unresolved_reasons=(),
    )
