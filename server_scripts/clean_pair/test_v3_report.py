"""Check the historical reference, independent episode counts and prefix invariants."""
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
    return [dict(task=task, episode=i, seed=100000 + i, instruction='Move "A", then B.',
                 v3=i % 2 == 0, v3_steps=100, step_limit=100, initial_sha256=f"{i:064x}")
            for task in report.official_clean() for i in range(count)]


class TestV3Report(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)

    def emit(self, rows, count):
        with redirect_stdout(StringIO()) as log:
            report.write_v3_report(self.out, rows, count)
        self.assertIn("未按初态配对", log.getvalue())
        self.assertIn("3888/5000 (77.76%)", log.getvalue())
        stem = "clean_v3_preview_8" if count == 8 else "clean_v3"
        return json.loads((self.out / f"{stem}.json").read_text())

    def test_v3_only_vs_historical_clean(self):
        preview = self.emit(sample(8), 8)
        self.assertEqual(preview["overall"]["episodes"], 400)
        rows = sample(20)
        data = self.emit(rows[::-1], 20)
        self.assertFalse(data["paired"])
        for stats, n, official in ((data["overall"], 1000, 3888), (data["splits"]["seen"], 920, 3582),
                                   (data["splits"]["unseen"], 80, 306), (data["tasks"]["place_a2b_left"], 20, 69)):
            self.assertEqual((stats["episodes"], stats["v3_success"]), (n, n // 2))
            self.assertEqual((stats["official_episodes"], stats["official_success"]), (5 * n, official))
            self.assertAlmostEqual(stats["delta_percentage_points"], 50 - 100 * official / (5 * n))
            self.assertFalse({"native_success", "retention_rate", "lost", "gained", "mcnemar_exact_two_sided"} & stats.keys())
        with (self.out / "clean_v3_episodes.csv").open(newline="") as stream:
            episodes = list(csv.DictReader(stream))
        self.assertEqual(len(episodes), 1000)
        self.assertNotIn("native", episodes[0])
        self.assertEqual(episodes[0]["instruction"], rows[0]["instruction"])
        with (self.out / "clean_v3_tasks.csv").open(newline="") as stream:
            self.assertEqual(len(list(csv.DictReader(stream))), 50)
        rows[0]["v3"] = False
        with self.assertRaisesRegex(ValueError, "prefix"):
            self.emit(rows, 20)

    def test_reject_invalid_panel(self):
        rows = sample(8)
        for change in (dict(episode=1), dict(seed=100001), dict(v3=0),
                       dict(v3_steps=101), dict(v3=False, v3_steps=99)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.emit([dict(rows[0], **change)] + rows[1:], 8)
        with self.assertRaisesRegex(ValueError, "official reference"):
            self.emit([dict(r, task="unexpected") for r in rows[:8]] + rows[8:], 8)
        with self.assertRaises(ValueError):
            self.emit(rows[:-1], 8)
        self.assertFalse(list(self.out.iterdir()))


if __name__ == "__main__":
    unittest.main()
