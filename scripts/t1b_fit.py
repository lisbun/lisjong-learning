"""T1 stage B: the fits in PyTorch, and the same scores in Rust.

A head is a directory of flat little-endian files, mapped read-only by every process:
`shared.f32`, `rows.f32`, `target.f64`, `count.i64` and `table.i64`. Each fit uses one
thread. Scores are always computed in double precision from the stored f32 weights.
"""

import math
import os
import struct
import subprocess
import sys
from array import array
from dataclasses import dataclass
from pathlib import Path

import torch

BATCH = 256
SCORE_BATCH = 2048
LEARNING_RATE = 1e-3
L2 = 1e-4
MAX_GRADIENT = 1e-6
MAX_NEWTON = 100
MODEL = "candidate-mlp-v1"
LINEAR_MODEL = "candidate-linear-v1"
MAX_DIFFERENCE = 1e-4
FILES = {"shared": "f", "rows": "f", "target": "d", "count": "q", "table": "q"}
_SUFFIX = {"f": "f32", "d": "f64", "q": "i64"}
_TYPES = {"f": torch.float32, "d": torch.float64, "q": torch.int64}


class FitError(RuntimeError):
    """A fit or a comparison missed its fixed condition. Nothing is retried."""


def file_name(name: str) -> str:
    return f"{name}.{_SUFFIX[FILES[name]]}"


def one_thread() -> None:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


class Head:
    """All training decisions of one network, in the order of their tables."""

    def __init__(self, folder: Path, shared: int, candidate: int):
        def load(name):
            path = folder / file_name(name)
            kind = FILES[name]
            size = path.stat().st_size
            each = array(kind).itemsize
            if size % each or not size:
                raise FitError(f"{path.name} is not whole")
            # A private mapping: the pages are shared until somebody writes, nobody does.
            return torch.from_file(
                str(path), shared=False, size=size // each, dtype=_TYPES[kind]
            )

        self.count, self.table = load("count"), load("table")
        self.shared = load("shared").view(-1, shared)
        self.rows = load("rows").view(-1, candidate)
        self.target = load("target")
        self.start = torch.cumsum(self.count, 0) - self.count
        n, total = len(self.count), int(self.count.sum())
        if (len(self.table), len(self.shared)) != (n, n) or (
            len(self.rows),
            len(self.target),
        ) != (total, total):
            raise FitError("the files of a head disagree")

    def of_tables(self, tables) -> torch.Tensor:
        """The decisions of these table numbers, in order."""
        wanted = torch.tensor(sorted(tables), dtype=torch.int64)
        return torch.nonzero(torch.isin(self.table, wanted)).flatten()

    def batch(self, decisions: torch.Tensor):
        """(shared, padded rows, mask, padded targets) of the decisions."""
        count = self.count[decisions]
        column = torch.arange(int(count.max()))
        mask = column < count[:, None]
        at = torch.where(mask, self.start[decisions][:, None] + column, 0)
        target = torch.where(mask, self.target[at], 0.0)
        return self.shared[decisions], self.rows[at], mask, target


def parameters(shared: int, candidate: int, width: int, seed: int) -> dict:
    """The start of L2a's scorer: PyTorch's own, in the order of the layers."""
    torch.manual_seed(seed)
    common = torch.nn.Linear(shared, width)
    own = torch.nn.Linear(candidate, width, bias=False)
    output = torch.nn.Linear(width, 1)
    return {
        "shared": common.weight,
        "bias": common.bias,
        "candidate": own.weight,
        "output": output.weight,
        "output_bias": output.bias,
    }


def network(weights: dict, shared, rows) -> torch.Tensor:
    common = shared @ weights["shared"].T + weights["bias"]
    hidden = torch.relu(common[:, None] + rows @ weights["candidate"].T)
    return (hidden @ weights["output"].T).squeeze(-1) + weights["output_bias"]


def linear(weights: dict, _shared, rows) -> torch.Tensor:
    return rows @ weights["linear"]


def losses(scores, mask, target) -> torch.Tensor:
    logs = torch.log_softmax(scores.masked_fill(~mask, -math.inf), dim=1)
    return -(target * logs.masked_fill(~mask, 0.0)).sum(1)


def _double(weights: dict) -> dict:
    return {name: value.detach().double() for name, value in weights.items()}


def mean_loss(head: Head, decisions, weights: dict, model=network) -> float:
    exact = _double(weights)
    parts = []
    with torch.no_grad():
        for part in decisions.split(SCORE_BATCH):
            shared, rows, mask, target = head.batch(part)
            scores = model(exact, shared.double(), rows.double())
            parts.append(float(losses(scores, mask, target).sum()))
    return math.fsum(parts) / len(decisions)


def train(head: Head, decisions, width: int, seed: int, epochs: int, held=None):
    """Adam from one start. Returns the weights and the held-out loss of each epoch."""
    weights = parameters(head.shared.shape[1], head.rows.shape[1], width, seed)
    adam = torch.optim.Adam(weights.values(), lr=LEARNING_RATE, weight_decay=0.0)
    order = torch.Generator()
    order.manual_seed(seed)
    curve = []
    for _ in range(epochs):
        shuffled = decisions[torch.randperm(len(decisions), generator=order)]
        for part in shuffled.split(BATCH):
            shared, rows, mask, target = head.batch(part)
            loss = losses(network(weights, shared, rows), mask, target.float()).mean()
            adam.zero_grad(set_to_none=True)
            loss.backward()
            adam.step()
        if held is not None:
            curve.append(mean_loss(head, held, weights))
            if not math.isfinite(curve[-1]):
                raise FitError("the loss is not finite")
    if any(not bool(torch.isfinite(w).all()) for w in weights.values()):
        raise FitError("a weight is not finite")
    return {k: v.detach() for k, v in weights.items()}, curve


def _linear_terms(head: Head, decisions, w, *, curvature: bool):
    """Mean loss, gradient and (if asked) Hessian, with the L2 term."""
    size = len(w)
    value, gradient = 0.0, torch.zeros(size, dtype=torch.float64)
    hessian = torch.zeros(size, size, dtype=torch.float64)
    for part in decisions.split(SCORE_BATCH):
        _, rows, mask, target = head.batch(part)
        rows = rows.double()
        scores = rows @ w
        value += float(losses(scores, mask, target).sum())
        share = torch.softmax(scores.masked_fill(~mask, -math.inf), dim=1)
        gradient += torch.einsum("bk,bkd->d", share - target, rows)
        if curvature:
            mean = torch.einsum("bk,bkd->bd", share, rows)
            spread = ((rows - mean[:, None]) * share.sqrt()[..., None]).reshape(
                -1, size
            )
            hessian += spread.T @ spread
    n = len(decisions)
    return (
        value / n + L2 / 2 * float(w @ w),
        gradient / n + L2 * w,
        hessian / n + L2 * torch.eye(size, dtype=torch.float64),
    )


def train_linear(head: Head, decisions) -> tuple[dict, dict]:
    """Damped Newton steps to the one minimum. Not reaching it is a STOP."""
    w = torch.zeros(head.rows.shape[1], dtype=torch.float64)
    for steps in range(MAX_NEWTON):
        value, gradient, hessian = _linear_terms(head, decisions, w, curvature=True)
        largest = float(gradient.abs().max())
        if largest <= MAX_GRADIENT:
            return {"linear": w}, {"steps": steps, "max_gradient": largest}
        step = torch.cholesky_solve(gradient[:, None], torch.linalg.cholesky(hessian))
        step, scale = step.flatten(), 1.0
        slope = float(gradient @ step)
        while (
            _linear_terms(head, decisions, w - scale * step, curvature=False)[0]
            > value - 1e-4 * scale * slope
        ):
            scale /= 2
            if scale < 1e-9:
                raise FitError("the linear fit cannot descend")
        w = w - scale * step
    raise FitError("the linear fit did not converge")


# -- files of a model ------------------------------------------------------------------


def to_bytes(weights: dict) -> bytes:
    """The stream that `score-neural` reads, or the linear model in f64."""
    if set(weights) == {"linear"}:
        w = weights["linear"].tolist()
        return f"{LINEAR_MODEL} {len(w)}\n".encode() + struct.pack(f"<{len(w)}d", *w)
    width, shared = weights["shared"].shape
    header = f"{MODEL} {shared} {weights['candidate'].shape[1]} {width}\n"
    names = ("shared", "bias", "candidate", "output", "output_bias")
    values = array("f")
    for name in names:
        values.extend(weights[name].flatten().tolist())
    return header.encode() + _little(values)


def _little(values: array) -> bytes:
    if sys.byteorder != "little":
        values = values[:]
        values.byteswap()
    return values.tobytes()


def from_bytes(data: bytes) -> dict:
    header, body = data.split(b"\n", 1)
    name, *sizes = header.decode("ascii").split(" ")
    sizes = [int(s) for s in sizes]
    if name == LINEAR_MODEL and len(body) == 8 * sizes[0]:
        w = struct.unpack(f"<{sizes[0]}d", body)
        return {"linear": torch.tensor(w, dtype=torch.float64)}
    if name != MODEL or len(sizes) != 3:
        raise FitError("not a known model")
    shared, candidate, width = sizes
    shapes = {
        "shared": (width, shared),
        "bias": (width,),
        "candidate": (width, candidate),
        "output": (1, width),
        "output_bias": (1,),
    }
    if len(body) != 4 * sum(math.prod(s) for s in shapes.values()):
        raise FitError("a model of another size")
    flat = torch.frombuffer(bytearray(body), dtype=torch.float32)
    parts = flat.split([math.prod(s) for s in shapes.values()])
    return {
        name: part.view(shape)
        for (name, shape), part in zip(shapes.items(), parts, strict=True)
    }


# -- scoring ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Scored:
    ids: tuple[int, ...]
    shared: tuple[float, ...]
    rows: tuple[tuple[float, ...], ...]


def score(weights: dict, decisions: list[Scored]) -> list[list[float]]:
    """Double precision; `decisions` may differ in their number of candidates."""
    model = linear if "linear" in weights else network
    exact, out = _double(weights), []
    for i in range(0, len(decisions), SCORE_BATCH):
        part = decisions[i : i + SCORE_BATCH]
        most = max(len(d.ids) for d in part)
        shared = _f32([v for d in part for v in d.shared]).view(len(part), -1)
        width = len(part[0].rows[0])
        blank = (0.0,) * width
        padded = [r for d in part for r in (*d.rows, *[blank] * (most - len(d.rows)))]
        rows = _f32([v for r in padded for v in r]).view(len(part), most, width)
        with torch.no_grad():
            values = model(exact, shared, rows).tolist()
        out += [v[: len(d.ids)] for v, d in zip(values, part, strict=True)]
    return out


def _f32(values: list) -> torch.Tensor:
    """What the files hold: every input is a f32 before it is a double."""
    return torch.tensor(values, dtype=torch.float32).double()


class RustScorer:
    """One `score-neural` process. The bytes sent are the ones that were hashed."""

    def __init__(self, worker: Path, model: bytes):
        self._process = subprocess.Popen(
            [os.fspath(worker), "score-neural"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            env={},
        )
        self._process.stdin.write(model)
        self._process.stdin.flush()
        if self._process.stdout.readline() != b"READY1\n":
            self.close()
            raise FitError("the Rust worker did not take the model")

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self) -> None:
        self._process.stdin.close()
        self._process.stdout.close()
        try:
            self._process.wait(10)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait()

    def score(self, decision: Scored) -> tuple[int, list[float]]:
        ids = decision.ids
        head = struct.pack(f"<{len(ids) + 1}I", len(ids), *ids)
        values = array("f", decision.shared)
        for row in decision.rows:
            values.extend(row)
        self._process.stdin.write(head + _little(values))
        self._process.stdin.flush()
        fields = self._process.stdout.readline().decode("ascii").split()
        if len(fields) != len(ids) + 2 or fields[0] != "S1":
            raise FitError("the Rust worker did not answer")
        pairs = [field.split(":") for field in fields[2:]]
        if [int(i) for i, _ in pairs] != list(ids):
            raise FitError("the Rust worker answered for other actions")
        return int(fields[1]), [float(s) for _, s in pairs]


def same_in_rust(worker: Path, model: bytes, decisions, scores) -> float:
    """The largest difference. A larger one, or another choice, is a STOP."""
    from scripts.t1b_stats import choice

    largest = 0.0
    with RustScorer(worker, model) as rust:
        for decision, mine in zip(decisions, scores, strict=True):
            best, theirs = rust.score(decision)
            gap = max(abs(a - b) for a, b in zip(mine, theirs, strict=True))
            if not gap <= MAX_DIFFERENCE or best != choice(decision.ids, mine):
                raise FitError("Rust and PyTorch disagree")
            largest = max(largest, gap)
    return largest
