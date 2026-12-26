"""T1 stage B: the fits, the model files and the comparison with Rust.

`cargo build --release --locked` first; needs torch. Synthetic numbers only.
python -m unittest scripts.test_t1b_fit
"""

import math
import tempfile
import unittest
from array import array
from pathlib import Path

import torch

from scripts import t1b_fit as fit
from scripts import t1b_stats as stats

WORKER = Path(__file__).resolve().parents[1] / "target/release/lisjong-learning"
SHARED, CANDIDATE = 5, 4


def write(folder: Path, tables: int = 12, each: int = 150, seed: int = 0) -> fit.Head:
    """Decisions whose targets follow a rule that the networks can learn."""
    rng = torch.Generator().manual_seed(seed)
    columns = {name: array(kind) for name, kind in fit.FILES.items()}
    for table in range(tables):
        for _ in range(each):
            n = int(torch.randint(2, 6, (1,), generator=rng))
            shared = torch.rand(SHARED, generator=rng)
            rows = torch.rand(n, CANDIDATE, generator=rng)
            sign = 1 if shared[0] > 0.5 else -1  # no linear model can see this
            target = torch.softmax(4 * sign * rows[:, 0].double(), 0)
            columns["shared"].extend(shared.tolist())
            columns["rows"].extend(rows.flatten().tolist())
            columns["target"].extend(target.tolist())
            columns["count"].append(n)
            columns["table"].append(table)
    folder.mkdir()
    for name, values in columns.items():
        (folder / fit.file_name(name)).write_bytes(values.tobytes())
    return fit.Head(folder, SHARED, CANDIDATE)


def scored(head: fit.Head, some) -> list[fit.Scored]:
    out = []
    for i in some:
        start, n = int(head.start[i]), int(head.count[i])
        rows = tuple(map(tuple, head.rows[start : start + n].tolist()))
        ids = tuple(range(3, 3 + 2 * n, 2))
        out.append(fit.Scored(ids, tuple(head.shared[i].tolist()), rows))
    return out


class FitTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fit.one_thread()
        cls.temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.root = Path(cls.temporary.name)
        cls.head = write(cls.root / "head")
        cls.every = cls.head.of_tables(range(12))
        cls.weights, cls.curve = fit.train(
            cls.head,
            cls.head.of_tables(range(9)),
            16,
            0,
            60,
            cls.head.of_tables([9, 10]),
        )
        cls.linear, cls.solved = fit.train_linear(cls.head, cls.every)

    def test_the_tables_are_apart(self):
        self.assertEqual(self.head.of_tables([1]).tolist(), list(range(150, 300)))
        self.assertEqual(
            self.head.table[self.head.of_tables([9, 2])].unique().tolist(), [2, 9]
        )

    def test_it_learns_what_the_linear_model_cannot(self):
        self.assertEqual(len(self.curve), 60)
        self.assertLess(self.curve[-1], self.curve[0] - 0.02)
        held = self.head.of_tables([11])
        linear = fit.mean_loss(self.head, held, self.linear, fit.linear)
        self.assertLess(fit.mean_loss(self.head, held, self.weights), linear - 0.02)

    def test_a_fit_repeats_to_the_bit_and_the_start_matters(self):
        some = self.head.of_tables([0, 1])
        first = fit.to_bytes(fit.train(self.head, some, 8, 1, 2)[0])
        watched = fit.train(self.head, some, 8, 1, 2, self.head.of_tables([2]))[0]
        self.assertEqual(first, fit.to_bytes(watched))  # looking changes nothing
        self.assertNotEqual(first, fit.to_bytes(fit.train(self.head, some, 8, 2, 2)[0]))

    def test_the_linear_fit_is_the_minimum(self):
        self.assertLessEqual(self.solved["max_gradient"], fit.MAX_GRADIENT)
        w = self.linear["linear"]
        value, gradient, _ = fit._linear_terms(
            self.head, self.every, w, curvature=False
        )
        self.assertLessEqual(float(gradient.abs().max()), 1e-6)
        for column in range(CANDIDATE):
            step = torch.zeros(CANDIDATE, dtype=torch.float64)
            step[column] = 1e-3
            for moved in (w + step, w - step):
                more = fit._linear_terms(self.head, self.every, moved, curvature=False)
                self.assertGreater(more[0], value)

    def test_the_loss_is_the_one_of_the_verdicts(self):
        some = self.head.of_tables([3])
        scores = fit.score(self.weights, scored(self.head, some.tolist()))
        mine = []
        for i, values in zip(some.tolist(), scores, strict=True):
            start = int(self.head.start[i])
            target = self.head.target[start : start + len(values)].tolist()
            mine.append(stats.cross_entropy(values, target))
        mean = math.fsum(mine) / len(mine)
        self.assertAlmostEqual(mean, fit.mean_loss(self.head, some, self.weights), 12)

    def test_files_that_disagree_are_refused(self):
        write(self.root / "cut")
        path = self.root / "cut" / "target.f64"
        path.write_bytes(path.read_bytes()[:-8])
        with self.assertRaisesRegex(fit.FitError, "disagree"):
            fit.Head(path.parent, SHARED, CANDIDATE)

    def test_a_model_survives_its_file(self):
        some = scored(self.head, range(30))
        for weights in (self.weights, self.linear):
            data = fit.to_bytes(weights)
            again = fit.from_bytes(data)
            self.assertEqual(fit.to_bytes(again), data)
            self.assertEqual(fit.score(again, some), fit.score(weights, some))
            with self.assertRaises(fit.FitError):
                fit.from_bytes(data[:-4])

    def test_rust_agrees_and_a_difference_stops(self):
        some = scored(self.head, range(200))
        data = fit.to_bytes(self.weights)
        scores = fit.score(self.weights, some)
        self.assertLess(fit.same_in_rust(WORKER, data, some, scores), 1e-9)
        moved = [list(s) for s in scores]
        moved[7][0] += 1.1e-4
        with self.assertRaisesRegex(fit.FitError, "disagree"):
            fit.same_in_rust(WORKER, data, some, moved)
        # Within the limit, but another choice.
        zero = fit.to_bytes({k: 0 * v for k, v in self.weights.items()})
        tied = [[0.0] * len(d.ids) for d in some]
        self.assertEqual(fit.same_in_rust(WORKER, zero, some, tied), 0)
        tied[4][-1] = 1e-6
        with self.assertRaisesRegex(fit.FitError, "disagree"):
            fit.same_in_rust(WORKER, zero, some, tied)

    def test_rust_refuses_a_broken_model(self):
        data = fit.to_bytes(self.weights)
        with self.assertRaises(fit.FitError):
            fit.RustScorer(WORKER, data.replace(b"mlp-v1", b"mlp-v2"))


if __name__ == "__main__":
    unittest.main()
