"""Issue #19 C2: the eleven semantic columns of a monzen drawn-tile turn. Player-safe.

Every value is read from one `DecisionContext` before any action is chosen: the own
closed hand and drawn tile, the public rivers, melds and dora indicators, the round and
seat winds and the exact legal discards. Never a teacher, a bot, a game ID, a later
state or any hidden truth. Training rows and inference requests share `request_v3`.

Columns, per legal discard (fixed scales, nothing estimated from data):

    shanten_gap               min(post-discard shanten - minimum over candidates, 2) / 2
    ukeire_gap                (group max - ukeire) / group max; group = same shanten
    kinds_gap                 same, over effective kinds with unseen copies left
    yakuhai_value             han of the kind as a triplet (dragon 1, round 1, seat 1) / 2
    yakuhai_pair_break        a yakuhai of which exactly two are held before the discard
    discard_dora              min(dora indicators pointing at the kind, 2) / 2
    remaining_same            unseen copies of the kind / 4 (not the live wall)
    middle_rank               a suited 3..7
    isolated                  one copy and no same-suit tile within 2 (honors: one copy)
    ukeire_gap_x_one_shanten  ukeire_gap if the minimum post-discard shanten is 1
    shanten_gap_x_ordinal     shanten_gap * own discard ordinal / 9

Shanten is lisjong `calculate_shanten` (standard, seven pairs, thirteen orphans), ukeire
the Policy-visible `ukeire_count`; one pre-discard `known_tile_counts` per decision is
shared by every candidate. A group whose maximum is 0 has gap 0. Red and ordinary
fives, hand and tsumogiri copies stay separate actions with their kind's columns. Shapes
the columns cannot express (multi-step shape, yaku plans, wait quality) are not claimed.
"""

from fractions import Fraction

from lisjong.belief.canonical_axes import tile_type_index
from lisjong.belief.tile_conservation import derive_remaining_tile_inventory
from lisjong.policy_contract import (
    DecisionContext,
    DiscardAction,
    InternalAction,
    TileCategory,
    TileType,
    Wind,
)
from lisjong.structural_efficiency import (
    StructuralShantenEvaluator,
    effective_tile_types,
    evaluate_post_discard_hands,
    known_tile_counts,
    ukeire_count,
)

from .discard_policy import C2, _action, _request

SEMANTIC_VERSION = "monzen-semantic-v1"
COLUMNS = (
    "shanten_gap",
    "ukeire_gap",
    "kinds_gap",
    "yakuhai_value",
    "yakuhai_pair_break",
    "discard_dora",
    "remaining_same",
    "middle_rank",
    "isolated",
    "ukeire_gap_x_one_shanten",
    "shanten_gap_x_ordinal",
)
_COPIES = 4
_WIND_RANK = {Wind.EAST: 1, Wind.SOUTH: 2, Wind.WEST: 3, Wind.NORTH: 4}
_DRAGONS = frozenset({5, 6, 7})


def dora_kind(indicator: TileType) -> TileType:
    """The dora an indicator points at: suits wrap 9 -> 1, winds and dragons cycle."""
    rank = indicator.rank
    if indicator.category is not TileCategory.HONOR:
        return TileType(indicator.category, rank % 9 + 1)
    if rank <= 4:
        return TileType(TileCategory.HONOR, rank % 4 + 1)
    return TileType(TileCategory.HONOR, (rank - 5 + 1) % 3 + 5)


def yakuhai_han(d: DecisionContext, kind: TileType) -> int:
    """Han of the kind as a triplet or quad: dragon 1, round wind 1, seat wind 1.

    A pair of yakuhai earns no han; this is the value if the set is completed.
    """
    if kind.category is not TileCategory.HONOR:
        return 0
    if kind.rank in _DRAGONS:
        return 1
    i = d.input
    seat = (int(i.self_seat) - int(i.round.dealer_seat)) % 4 + 1
    return int(kind.rank == seat) + int(kind.rank == _WIND_RANK[i.round.round_wind])


def _gap(top: int, value: int) -> Fraction:
    return Fraction(top - value, top) if top else Fraction(0)


def semantic_columns(d: DecisionContext) -> dict[int, tuple[float, ...]]:
    """The C2 columns of every legal discard, by action ID. Fails closed."""
    i = d.input
    own, me = i.own_hand, i.players[i.self_seat]
    discards = list(d.legal_actions)
    if (
        own.drawn_tile is None
        or me.melds
        or len(own.concealed_tiles) != 14
        or len(discards) < 2
        or any(type(a) is not DiscardAction for a in discards)
    ):
        raise ValueError("C2 columns need a closed drawn-tile turn of discards only")
    ids = [_action(a) for a in discards]
    if len(set(ids)) != len(ids):
        raise ValueError("ambiguous action identity")
    ordinal = len(me.discards) + 1

    evaluator = StructuralShantenEvaluator()
    known = known_tile_counts(i)  # once per decision, shared by every candidate
    post = evaluate_post_discard_hands(i, discards, evaluator)
    facts = []
    for e in post:
        hand, s = e.post_discard_hand, e.post_discard_shanten
        effective = effective_tile_types(hand, s, evaluator)
        facts.append(
            (
                s,
                ukeire_count(hand, known, s, evaluator),
                sum(1 for t in effective if _COPIES - known.get(t, 0) > 0),
            )
        )
    low = min(s for s, _, _ in facts)
    top_u, top_k = {}, {}
    for s, u, k in facts:
        top_u[s] = max(top_u.get(s, 0), u)
        top_k[s] = max(top_k.get(s, 0), k)

    counts: dict[TileType, int] = {}
    for t in own.concealed_tiles:
        counts[t.tile_type] = counts.get(t.tile_type, 0) + 1
    dora: dict[TileType, int] = {}
    for t in i.round.dora_indicators:
        k = dora_kind(t.tile_type)
        dora[k] = dora.get(k, 0) + 1
    remaining = derive_remaining_tile_inventory(i).remaining_tile_counts

    out = {}
    for action_id, action, (s, u, k) in zip(ids, discards, facts, strict=True):
        kind = action.tile.tile_type
        held = counts[kind]
        suited = kind.category is not TileCategory.HONOR
        neighbors = suited and any(
            counts.get(TileType(kind.category, r), 0)
            for r in range(max(1, kind.rank - 2), min(9, kind.rank + 2) + 1)
            if r != kind.rank
        )
        han = yakuhai_han(d, kind)
        shanten_gap = Fraction(min(s - low, 2), 2)
        ukeire_gap = _gap(top_u[s], u)
        values = (
            shanten_gap,
            ukeire_gap,
            _gap(top_k[s], k),
            Fraction(han, 2),
            Fraction(int(han > 0 and held == 2)),
            Fraction(min(dora.get(kind, 0), 2), 2),
            Fraction(remaining[tile_type_index(kind)], _COPIES),
            Fraction(int(suited and 3 <= kind.rank <= 7)),
            Fraction(int(held == 1 and not neighbors)),
            ukeire_gap if low == 1 else Fraction(0),
            shanten_gap * ordinal / 9,
        )
        if not all(0 <= v <= 1 for v in values):
            raise ValueError("a C2 column outside [0, 1]")
        out[action_id] = tuple(float(v) for v in values)
    return out


def request_v3(d: DecisionContext) -> tuple[bytes, dict[int, DiscardAction]]:
    """`D3 draw hand legal id:c1,..,c11 ...`: the D1 request plus the columns, by ID.

    Columns follow the ascending legal action IDs one to one. Floats are written with
    `repr` (shortest round trip), so the worker reads the exact values.
    """
    base, actions = _request(d)
    columns = semantic_columns(d)
    if set(columns) != set(actions):
        raise ValueError("columns do not match the legal actions")
    head = base.rstrip(b"\n").split(b" ", 1)[1]
    fields = [
        f"{a}:{','.join(repr(v) for v in columns[a])}".encode("ascii")
        for a in sorted(actions)
    ]
    return C2.request + head + b" " + b" ".join(fields) + b"\n", actions


def training_row_v3(d: DecisionContext, teacher: InternalAction) -> bytes:
    """`T3` row of the same observation. The label never enters the columns."""
    if teacher not in d.legal_actions:
        raise ValueError("teacher not in exact legal set")
    request, _ = request_v3(d)
    return C2.label + f"{_action(teacher)} ".encode("ascii") + request


def project_v1(row: bytes) -> bytes:
    """The `T1` row a `T3` row extends: drop the columns, rename the tags."""
    head, label, tag, draw, hand, legal, *_ = row.split(b" ")
    if (head + b" ", tag + b" ") != (C2.label, C2.request) or not row.endswith(b"\n"):
        raise ValueError("not a C2 training row")
    return b"T1 " + b" ".join((label, b"D1", draw, hand, legal)) + b"\n"


def split_row_v3(row: bytes) -> tuple[int, bytes, list[int], list[tuple[float, ...]]]:
    """Label, label-free `D3` request, legal IDs and their columns, of a `T3` row."""
    head, label, request = row.split(b" ", 2)
    fields = request.split()
    if head + b" " != C2.label or fields[:1] != [C2.request.strip()]:
        raise ValueError("not a C2 training row")
    legal = [int(v) for v in fields[3].split(b",")]
    columns = []
    for key, pair in zip(legal, fields[4:], strict=True):
        name, _, raw = pair.partition(b":")
        if name != str(key).encode("ascii"):
            raise ValueError("columns out of order")
        values = tuple(float(v) for v in raw.split(b","))
        if len(values) != len(COLUMNS):
            raise ValueError("wrong column count")
        columns.append(values)
    if int(label) not in legal:
        raise ValueError("teacher outside the legal set")
    return int(label), request, legal, columns
