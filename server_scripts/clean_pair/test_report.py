"""CPU regression with synthetic pairs, including balanced flips and complete loss."""
from contextlib import redirect_stdout
import csv
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

if __package__:
    from . import report
else:
    import report


def sample(count):
    tasks = [f"task_{i:02d}" for i in range(46)] + sorted(report.UNSEEN)
    return [dict(task=t, episode=e, seed=100000 + e, instruction='Pick up "A", then B.',
                 native=e % 4 < 2, v3=e % 2 == 0, native_steps=100, v3_steps=100,
                 step_limit=100, initial_sha256=f"{e:064x}") for t in tasks for e in range(count)]


class TestReport(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)

    def emit(self, rows, count):
        with redirect_stdout(StringIO()) as log:
            report.write_report(self.out, rows, count)
        self.log = log.getvalue()
        stem = report.PREVIEW if count == 8 else report.FULL
        return json.loads((self.out / f"{stem}.json").read_text())

    def test_balanced_flips_and_prefix(self):
        preview = self.emit(sample(8), 8)
        self.assertEqual(preview["overall"]["episodes"], 400)
        rows = sample(20)
        data = self.emit(rows[::-1], 20)
        self.assertEqual(data["splits"]["seen"]["episodes"], 920)
        self.assertEqual(data["splits"]["unseen"]["episodes"], 80)
        s = data["overall"]
        self.assertEqual((s["native_success"], s["v3_success"], s["net"]), (500, 500, 0))
        self.assertEqual([s[k] for k in ("retained", "lost", "gained", "both_fail")], [250] * 4)
        self.assertEqual((s["retention_rate"], s["loss_rate"]), (.5, .5))
        self.assertEqual(s["task_bootstrap_delta_pp_95"], [0, 0])
        self.assertEqual(s["mcnemar_exact_two_sided"], 1.)
        with (self.out / "native_vs_v3_pairs.csv").open(newline="") as stream:
            pairs = list(csv.DictReader(stream))
        self.assertEqual(len(pairs), 1000)
        self.assertEqual(pairs[0]["instruction"], rows[0]["instruction"])
        self.assertEqual([r["outcome"] for r in pairs[:4]], ["retained", "lost", "gained", "both_fail"])
        with (self.out / "native_vs_v3_tasks.csv").open(newline="") as stream:
            self.assertEqual(len(list(csv.DictReader(stream))), 50)
        rows[0]["native"] = False
        with self.assertRaisesRegex(ValueError, "prefix"):
            self.emit(rows, 20)

    def test_no_native_success_and_task_bootstrap(self):
        rows = [dict(r, native=False, v3=r["task"] == "place_a2b_left") for r in sample(8)]
        data = self.emit(rows, 8)
        self.assertIsNone(data["overall"]["retention_rate"])
        self.assertIsNone(data["overall"]["loss_rate"])
        self.assertEqual(data["splits"]["seen"]["mcnemar_exact_two_sided"], 1.)
        unseen = data["splits"]["unseen"]
        self.assertEqual(unseen["delta_percentage_points"], 25.)
        self.assertEqual(unseen["task_bootstrap_delta_pp_95"], [0., 75.])
        self.assertEqual(unseen["mcnemar_exact_two_sided"], 2 / 256)

    def test_extreme_exact_p(self):
        data = self.emit([dict(r, native=True, v3=False) for r in sample(20)], 20)
        self.assertEqual(data["overall"]["mcnemar_exact_two_sided"], 2.**-999)
        self.assertIn(f"{2.**-999:.6e}", self.log)
        self.assertEqual(data["overall"]["task_bootstrap_delta_pp_95"], [-100., -100.])

    def test_incomplete_or_invalid(self):
        rows = sample(8)
        with self.assertRaises(ValueError):
            self.emit(rows[:-1], 8)
        for change in (dict(episode=1), dict(seed=100001), dict(v3=0), dict(native_steps=101),
                       dict(step_limit=101), dict(task="extra"), dict(instruction="")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.emit([dict(rows[0], **change)] + rows[1:], 8)
        self.assertFalse(list(self.out.iterdir()))


if __name__ == "__main__":
    unittest.main()
