"""Regression tests on synthetic paired outcomes. Never consume an experimental run."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

if __package__:
    from . import report
else:
    import report


def plan(size=20):
    trained = [f"t{i:02}" for i in range(46)]
    tasks = trained + sorted(report.UNSEEN) if size == 20 else trained[:1]
    return dict(tasks=tasks, trained=trained, limits=dict.fromkeys(tasks, 200), size=size, workers_per_gpu=2)


NA = ("N", "A")
RGB = ("L", "Rz", "Rp")


def sample(p, count, arms):
    rows = []
    for domain in ("random", "clean"):
        for t in p["tasks"]:
            for i in range(count):
                results = dict(N=i % 4 < 2, A=i % 2 == 0, L=i % 4 < 2, Rz=i % 4 == 1, Rp=False)
                for arm in arms:
                    controls = 42 if results[arm] else 200
                    rows.append(dict(domain=domain, task=t, arm=arm, episode=i, seed=730000+i,
                                     instruction='lift "this", please', step_limit=200,
                                     initial_sha256=f"{i:064x}", noise_sha256="d"*64,
                                     status="ok", reason="", controls=controls, chunks=(controls+23)//24,
                                     success=results[arm]))
    return rows


class Reports(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.plan = plan()

    def test_full_and_prefix(self):
        prev = sample(self.plan, 8, NA)
        p = report.summarize(self.out, self.plan, 8, NA, prev)
        self.assertTrue(p["preview"])
        rows = sample(self.plan, 20, NA)
        r = report.summarize(self.out, self.plan, 20, NA, rows[::-1])
        self.assertFalse(r["preview"])
        for d in ("random", "clean"):
            c = r["domains"][d]["comparisons"]["A-N"]
            self.assertEqual(c["overall"]["paired"], 1000)
            self.assertEqual(c["overall"]["loss_rate"], 0.5)
            for k in ("lost", "gained", "both_fail", "retained"):
                self.assertEqual(c["overall"][k], 250)
            self.assertEqual(c["overall"]["ci95_pp"], [0., 0.])
            self.assertEqual(c["splits"]["seen"]["paired"], 920)
            self.assertEqual(c["splits"]["unseen"]["paired"], 80)
            self.assertIsNone(c["splits"]["unseen"]["ci95_pp"])
        folder = self.out / "reports/NA_n20"
        for basename, n in (("tasks", 100), ("episodes", 4000), ("pairs", 2000)):
            with (folder / f"{basename}.csv").open(newline="") as f:
                data = list(csv.DictReader(f))
            self.assertEqual(len(data), n)
            if basename == "pairs":
                self.assertEqual(data[0]["instruction"], 'lift "this", please')
        rows[0]["success"] = False
        rows[0].update(controls=200, chunks=9)
        with self.assertRaisesRegex(ValueError, "terminal"):
            report.summarize(self.out, self.plan, 20, NA, rows)

    def test_rgb_contrasts(self):
        rows = sample(self.plan, 20, RGB)
        r = report.summarize(self.out, self.plan, 20, RGB, rows)
        self.assertEqual(r["draws"], 20_000)
        self.assertIsNone(r["noninferiority_margin_pp"])
        for name, d in r["domains"].items():
            comparisons = d["comparisons"]
            self.assertEqual(comparisons["L-Rz"]["primary"], name == "random")
            for k, expected in (("L-Rz", 25), ("L-Rp", 50), ("Rz-Rp", 25)):
                s = comparisons[k]["overall"]
                self.assertEqual(s["delta_pp"], expected)
                self.assertEqual(s["ci95_pp"], [expected, expected])
                self.assertEqual(set(s["sensitivity_pp"]), {"1", "2", "5"})
                self.assertEqual(s["net"], s["gained"] - s["lost"])
                self.assertEqual(s["lost"], 0)
            self.assertIsNone(comparisons["Rz-Rp"]["overall"]["loss_rate"])

    def test_missing_pending_not_failures(self):
        rows = sample(self.plan, 8, RGB)
        rows[0].update(status="missing", reason="reset mismatch", success=None)
        rows[3].update(status="pending", success=None)
        d = report.summarize(self.out, self.plan, 8, RGB, rows)["domains"]["random"]
        self.assertEqual(d["coverage"]["L"]["reasons"]["reset mismatch"], 1)
        s = d["comparisons"]["L-Rz"]["overall"]
        self.assertEqual([s[k] for k in ("missing", "pending", "paired")], [1, 1, 398])
        self.assertIsNone(s["delta_pp"])
        self.assertIsNone(s["ci95_pp"])
        self.assertEqual(d["comparisons"]["Rz-Rp"]["overall"]["paired"], 400)
        rows[0]["success"] = False
        with self.assertRaises(ValueError):
            report.summarize(self.out, self.plan, 8, RGB, rows)

    def test_whole_task_resampling(self):
        # A single binary value repeated within task. Episode bootstrap would be much narrower.
        rows = sample(self.plan, 20, NA)
        for r in rows:
            r.update(controls=200, chunks=9, success=(r["arm"] == "A") == (self.plan["tasks"].index(r["task"]) < 25))
        d = report.summarize(self.out, self.plan, 20, NA, rows)["domains"]["random"]
        s = d["comparisons"]["A-N"]["overall"]
        self.assertEqual(s["net"], 0)
        self.assertLessEqual(s["ci95_pp"][0], -24)
        self.assertGreaterEqual(s["ci95_pp"][1], 24)

    def test_smoke_and_invalid_inputs(self):
        p = plan(1)
        rows = sample(p, 1, NA)
        r = report.summarize(self.out, p, 1, NA, rows)
        self.assertTrue(r["smoke"])
        for change in ({"noise_sha256": "1"*64}, {"initial_sha256": "2"*64}, {"instruction": "mismatch"},
                       {"step_limit": 130}, {"controls": 42, "success": False}, {"seed": 100000}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                report.summarize(self.out, p, 1, NA, [dict(rows[0], **change)] + rows[1:])
        for bad in (rows[1:], rows + rows[:1]):
            with self.assertRaises(ValueError):
                report.summarize(self.out, p, 1, NA, bad)

    def test_budget_uses_actuals_and_logs(self):
        b = report.budget(self.out, self.plan)
        self.assertEqual(sum(v.get("planned_rollouts", 0) for v in b["projected"].values()), 10000)
        self.assertEqual(sum(v.get("remaining_steps", 0) for v in b["projected"].values()), 31050)
        self.assertAlmostEqual(b["projected_hours"], (6049*3 + 10269*15)/3600)
        self.assertEqual(b["recorded_hours"], 0)
        log = [dict(stage=stage, gpus=g, completed=c, seconds=t)
               for stage, g, c, t in (("NA8", 8, False, 500.), ("NA8", 8, True, 1500.),
                                      ("time_N", 1, True, 600.), ("L", 8, True, 7500.))]
        (self.out / "stages.jsonl").write_text("".join(json.dumps(r)+"\n" for r in log))
        progress = self.out / "training/Rz/progress.json"
        progress.parent.mkdir(parents=True)
        progress.write_text(json.dumps(dict(arm="Rz", steps=10350, step=350, session_steps=100,
                                            elapsed_seconds=98.)))
        b = report.budget(self.out, self.plan)
        self.assertAlmostEqual(b["recorded_gpu_hours"], (9500*8+600)/3600)
        self.assertNotIn("L", b["projected"])
        self.assertEqual(b["projected"]["Rz"]["seconds"], 9800.)
        self.assertAlmostEqual(b["projected"]["RGB8"]["seconds"], 3000.)
        self.assertEqual(b["projected"]["Rp"]["seconds"], 7500.)
        self.assertIn("panel", b["unknown"])


if __name__ == "__main__":
    unittest.main()
