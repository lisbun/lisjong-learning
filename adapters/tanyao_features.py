"""Issue #25 C3: the C2 columns of a monzen drawn-tile turn plus `tanyao_gap`. Player-safe.

    tanyao_gap = min(t - min(t), 2) / 2

t is the post-discard standard-form distance of the 13 remaining closed tiles when only
the suited 2..8 may be used (lisjong `calculate_restricted_standard_shanten`, public
since lisjong #400). min(t) runs over every legal discard, not only the minimum-shanten
ones. Red and ordinary fives are the same kind; the C2 red feature is untouched.

t is a structural distance: no seven pairs or thirteen orphans, no unseen copies, no
other yaku and no promise of a legal win. Removing one tile raises t by at most 1, so
for one hand the column is 0 or 0.5; the cap is kept as the fixed definition.

C2 rows, requests, models and their worker path are unchanged. A C3 row is the C2 row of
the same observation with one more value per candidate (`project_c2`). Training rows and
inference requests share `request_v4`, so columns, scales, order and legal set agree.
"""

from fractions import Fraction

from lisjong.policy_contract import (
    DecisionContext,
    DiscardAction,
    InternalAction,
    TileCategory,
    TileType,
)
from lisjong.structural_efficiency import post_discard_concealed_hand

from .discard_policy import C2, C3, _action
from .semantic_features import COLUMNS, request_v3

TANYAO_VERSION = "monzen-semantic-v2"
COLUMNS_C3 = (*COLUMNS, "tanyao_gap")
SIMPLES = frozenset(
    TileType(category, rank)
    for category in (TileCategory.MANZU, TileCategory.PINZU, TileCategory.SOUZU)
    for rank in range(2, 9)
)


def tanyao_distances(d: DecisionContext) -> dict[int, int]:
    """t of every legal discard of a closed 14-tile turn, by action ID. Fails closed."""
    # Only here, so that S2's other parts also load with a lisjong before #400.
    from lisjong.hand_evaluation import calculate_restricted_standard_shanten

    own = d.input.own_hand
    if (
        own.drawn_tile is None
        or d.input.players[d.input.self_seat].melds
        or len(own.concealed_tiles) != 14
        or any(type(a) is not DiscardAction for a in d.legal_actions)
    ):
        raise ValueError("C3 columns need a closed drawn-tile turn of discards only")
    by_kind: dict[TileType, int] = {}
    out = {}
    for a in d.legal_actions:
        kind = a.tile.tile_type
        if kind not in by_kind:
            hand = post_discard_concealed_hand(own.concealed_tiles, a.tile)
            by_kind[kind] = calculate_restricted_standard_shanten(hand, SIMPLES)
        out[_action(a)] = by_kind[kind]
    return out


def tanyao_gaps(distances: dict[int, int]) -> dict[int, float]:
    low = min(distances.values())
    return {a: float(Fraction(min(t - low, 2), 2)) for a, t in distances.items()}


def request_v4(d: DecisionContext) -> tuple[bytes, dict[int, DiscardAction]]:
    """`D4 draw hand legal id:c1,..,c12 ...`: the `D3` request plus `tanyao_gap`."""
    base, actions = request_v3(d)
    gaps = tanyao_gaps(tanyao_distances(d))
    if set(gaps) != set(actions):
        raise ValueError("columns do not match the legal actions")
    _, draw, hand, legal, *fields = base.rstrip(b"\n").split(b" ")
    fields = [
        field + f",{gaps[a]!r}".encode("ascii")
        for a, field in zip(sorted(actions), fields, strict=True)
    ]
    return C3.request + b" ".join((draw, hand, legal, *fields)) + b"\n", actions


def training_row_v4(d: DecisionContext, teacher: InternalAction) -> bytes:
    """`T4` row of the same observation. The label never enters the columns."""
    if teacher not in d.legal_actions:
        raise ValueError("teacher not in exact legal set")
    request, _ = request_v4(d)
    return C3.label + f"{_action(teacher)} ".encode("ascii") + request


def project_c2(row: bytes) -> bytes:
    """The `T3` row a `T4` row extends: drop `tanyao_gap`, rename the tags."""
    split_row_v4(row)
    _, label, _, draw, hand, legal, *fields = row.rstrip(b"\n").split(b" ")
    fields = [f.rpartition(b",")[0] for f in fields]
    request = C2.request + b" ".join((draw, hand, legal, *fields)) + b"\n"
    return C2.label + label + b" " + request


def split_row_v4(row: bytes) -> tuple[int, bytes, list[int], list[tuple[float, ...]]]:
    """Label, label-free `D4` request, legal IDs and their twelve columns, of a `T4` row."""
    head, label, request = row.split(b" ", 2)
    fields = request.rstrip(b"\n").split(b" ")
    if (
        head + b" " != C3.label
        or fields[0] + b" " != C3.request
        or not row.endswith(b"\n")
    ):
        raise ValueError("not a C3 training row")
    legal = [int(v) for v in fields[3].split(b",")]
    columns = []
    for key, pair in zip(legal, fields[4:], strict=True):
        name, _, raw = pair.partition(b":")
        if name != str(key).encode("ascii"):
            raise ValueError("columns out of order")
        values = tuple(float(v) for v in raw.split(b","))
        if len(values) != len(COLUMNS_C3):
            raise ValueError("wrong column count")
        columns.append(values)
    if int(label) not in legal:
        raise ValueError("teacher outside the legal set")
    return int(label), request, legal, columns
