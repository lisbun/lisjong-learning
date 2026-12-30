"""Stage C: the config of each part, from a made-up stage B and ledger.

Needs lisjong-arena with its tests. No real model, lesson, teacher, ledger or game.
"""

import json
import unittest
from pathlib import Path
from unittest import mock

from scripts import t1c_plan as plan
from scripts import t1c_prepare as tp
from scripts import t1c_rounds as rounds
from scripts import t1c_stable as stable
from scripts import t1c_store as store
from scripts import t1c_teach as tt
from scripts import test_t1c_step as base


def chosen(head: str) -> tuple[dict[str, int], int]:
    """(epochs, width) as stage B itself writes them, from made-up curves.

    Every size and width has its own best epoch; the width of stage C has the least loss.
    """
    sizes = tp.tr.td.CONFIG.plan
    curves = {}
    for n in (sizes.tables, sizes.half_tables):
        for k, w in enumerate(sizes.widths):
            ours = w == tt.WIDTHS[head]
            best = plan.EPOCHS[head] if ours and n == sizes.tables else n // 70 + 2 * k
            curve = [1.0] * sizes.epochs
            curve[best - 1] = 0.1 if ours else 0.5
            for init in tp.tr.tp.INITS:
                curves[tp.tr.tp.model_name(n, w, init)] = curve
    return tp.tr.decided(curves, sizes)


class PrepareTest(base.StepTest):
    """With the computer, the ledger and the teacher of the tests of the step."""

    def setUp(self):
        super().setUp()
        self.artifact = self.top / "artifact"
        self.out = self.top / "made.json"
        self.frozen = {"kept": list(tt.SCOPE.kept), "heads": {}}
        # The teacher of stage B's own run, which asks for the probabilities.
        teacher = tp.tr.Run.teacher(mock.Mock(bot="bot"))
        self.frozen["teacher"] = tp.tr._json_digest(teacher.to_document())
        self.files = {}
        for head, width in tt.WIDTHS.items():
            name, data = f"nn-140-{width}-init-0", f"weights of {head}".encode()
            self.files[f"{tp.OUT}/models/{head}/{name}"] = data
            epochs, best = chosen(head)
            self.frozen["heads"][head] = {
                "width": best,
                "epochs": epochs,
                "decisions": plan.BASE[head],
                "models": {name: store.digest(data)},
            }
        for head, name in tt._files():
            self.files[f"{tp.OUT}/train/{head}/{name}"] = f"{head} {name}".encode()
        self.write()

    def write(self, **change):
        records = {
            "frozen.json": {**self.frozen, **change},
            "scope.json": {"kept": list(tt.SCOPE.kept)},
        }
        records = {k: json.dumps(v).encode() for k, v in records.items()}
        files = self.files | {f"{tp.OUT}/{k}": v for k, v in records.items()}
        for name, data in files.items():
            path = self.artifact / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        lines = [f"{store.digest(data)}  {name}\n" for name, data in files.items()]
        sums = "".join(lines).encode()
        (self.artifact / "SHA256SUMS").write_bytes(sums)
        for name, data in (
            ("SUMS", sums),
            ("FROZEN", records["frozen.json"]),
            ("SCOPE", records["scope.json"]),
        ):
            patcher = mock.patch.object(tp, name, store.digest(data))
            patcher.start()
            self.addCleanup(patcher.stop)

    def local(self) -> dict:
        found = json.loads(self.config_path().read_text())
        return {k: found[k] for k in ("paths", "pins", "allocations", "judgement")}

    def config_path(self) -> Path:
        self.config()
        return self.top / "config.json"

    def test_the_rounds(self):
        local = self.local()
        local["pins"] |= {"arena": base.ARENA}
        found = tp.write(local, tp.asking(local, self.artifact), self.out)
        _, run = tp.ts.run_of(found)
        self.assertEqual(run.plan.rounds, base.ROUNDS)
        self.assertEqual(run.plan.sizes, rounds.Sizes())
        for head, own in run.plan.m0.items():
            self.assertEqual(store.digest((run.m0 / f"{head}.bin").read_bytes()), own)
        tt.stage_b_data(run.stage_b, run.plan.stage_b)
        asked = tp.analyzing(base.BOT).to_document()
        self.assertEqual(run.plan.teacher, rounds._digest(asked))
        self.assertEqual(run.plan.stable["policy_identity"], tp.STABLE)
        self.assertFalse(any("answers" in str(p) for p in self.top.rglob("*")))
        with self.assertRaises(FileExistsError):
            tp.write(local, found.__dict__, self.out)

    def test_another_stage_b(self):
        heads = self.frozen["heads"]
        epochs = heads["turn"]["epochs"]
        self.assertEqual(len(set(epochs.values())), 4)
        plain = tp.tr._json_digest(base.BOT.to_document())
        for change in (
            {"kept": ["discard"]},
            {"teacher": "0" * 64},
            {"teacher": plain},
            {"heads": heads | {"turn": heads["turn"] | {"width": 256}}},
            {
                "heads": heads
                | {"turn": heads["turn"] | {"epochs": epochs | {"140-1024": 5}}}
            },
            {"heads": heads | {"turn": heads["turn"] | {"decisions": 1}}},
            {
                "heads": heads
                | {"turn": heads["turn"] | {"models": {"nn-140-1024-init-0": "0" * 64}}}
            },
        ):
            self.write(**change)
            with (
                self.subTest(change=str(change)[:60]),
                self.assertRaises(tp.PrepareStop),
            ):
                tp.asking(self.local(), self.artifact)
        self.write()
        (self.artifact / tp.OUT / "train/turn/count.i64").write_bytes(b"other")
        with self.assertRaisesRegex(tp.PrepareStop, "not the fixed file"):
            tp.asking(self.local(), self.artifact)

    def test_the_comparison_and_its_main_part(self):
        before = self.config()
        local = self.local()
        same = mock.Mock(to_document=lambda: base.small.STABLE)
        patcher = mock.patch.object(tp, "catalog_participant", lambda *_: same)
        patcher.start()
        self.addCleanup(patcher.stop)
        with self.at(rounds, base.asked("round-3-back")):
            with self.assertRaisesRegex(tp.PrepareStop, "not over"):
                tp.against_stable(local, before)
        with self.at(rounds, base.asked(None)):
            plans = tp.against_stable(local, before)
        made = tp.write(local, plans, self.out)
        _, run = tp.ts.run_of(made)
        self.assertEqual(run.plan.screening, base.SCREENING)
        self.assertEqual(run.plan.model, {"turn": "x"})
        self.assertEqual(run.plan.asking, run.asked.plan.digest)
        mark = self.top / "root" / stable.SCREENING_VERDICT / "confirmed.json"
        mark.parent.mkdir()
        mark.write_text("{}")
        for blocks, fine in ((len(base.MAIN), True), (len(base.MAIN) + 1, False)):
            with (
                self.subTest(blocks=blocks),
                self.at(stable, stable.State("after", None, seal=blocks)),
            ):
                if fine:
                    plans = tp.main_comparison(local, made)
                    found = tp.write(local, plans, self.top / "main.json")
                    self.assertEqual(tuple(found.main["seeds"]), base.MAIN)
                else:
                    with self.assertRaises(rounds.RoundStop):
                        tp.main_comparison(local, made)


if __name__ == "__main__":
    unittest.main()
