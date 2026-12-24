"""CPU panel regression. Optionally pass the private historical paired.csv to replay Geo1."""
import csv
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import panel as p
from patch_evaluator import first_observation, patch_evaluator

FAKE_SHA = "a" * 64
ARCHIVE = None


class PanelTest(unittest.TestCase):
    def test_first_observation(self):
        src = (p.KIT / "evaluation/run.py").read_text()
        if "def first_observation(" not in src:
            src = patch_evaluator(src)
        self.assertIn("initial = first_observation(env,", src)
        self.assertIn("initial = None", src)
        views = np.zeros((3, 2, 2, 3), dtype=np.uint8)
        state = np.arange(14)
        env = SimpleNamespace()
        data = first_observation(env, views, state)
        self.assertEqual(data["state"], state.tolist())
        self.assertIn("bounds", data["unavailable"])
        actor = SimpleNamespace(get_name=lambda: "abc", get_pose=lambda: SimpleNamespace(p=state[:3], q=state[:4]))
        env.scene = SimpleNamespace(get_all_actors=lambda: [actor])
        env.table_xy_bias, env.table_z_bias = [0, 0], 0
        env.get_cluttered_table = lambda n=10, x=[-.6, .6], y=[-.34, .34], z=[.741]: None
        env.record_cluttered_objects = [dict(object_type="box", object_index=np.int64(3))]
        data = first_observation(env, views, state)
        self.assertNotIn("unavailable", data)
        self.assertEqual(data["bounds"][0], [-.6, .6])
        self.assertEqual(data["clutter"], [("box", "3")])
        json.dumps(data, allow_nan=False)

    def test_resume(self):
        task = "demo"
        rows = [dict(seed=100000 + i, episode=i, instruction="test") for i in range(20)]
        panel = dict(language=dict(files_sha256="1234"), step_limit=100, accepted=rows)
        panels = {task: panel}
        with TemporaryDirectory() as tmp, patch.object(p, "S", Path(tmp)):
            cache = p.folder(p.S, task, panel) / f"MT-M1+_{FAKE_SHA[:16]}"
            for r in rows:
                result = dict(task=task, domain="random", mode="MT-M1+", protocol=p.PROTOCOL,
                              head_sha256=FAKE_SHA, step_limit=100, success=False, controls=100, chunks=5,
                              initial=dict(state=[0]*14, rgb_sha256="0"*64), **r)
                p.write_json(cache / f"{r['seed']}.json", result)
            for n in (8, 20):
                p.write_json(cache / f"summary_{n}.json", {})
            self.assertEqual(p.read_panel(p.S, FAKE_SHA, panels, 20), {task: [False]*20})
            (cache / "100013.json").unlink()
            self.assertIsNotNone(p.read_panel(p.S, FAKE_SHA, panels, 8, resume=True))
            self.assertIsNone(p.read_panel(p.S, FAKE_SHA, panels, 20, resume=True))
            self.assertTrue((cache / "summary_8.json").exists())
            self.assertFalse((cache / "summary_20.json").exists())
            (cache / "100003.json").write_text("{")
            with self.assertRaises(ValueError):
                p.read_panel(p.S, p.V3_SHA256, panels, 8, resume=True)
            with self.assertRaises(ValueError):
                p.read_panel(p.BASE, FAKE_SHA, panels, 8, resume=True)
            self.assertIsNone(p.read_panel(p.S, FAKE_SHA, panels, 8, resume=True))
            self.assertTrue(list(cache.glob("100003.json.stale.*")))
            self.assertTrue((cache / "100004.json").exists())
            self.assertFalse((cache / "summary_8.json").exists())
            with patch.object(p, "BASE", p.S.parent):
                self.assertIsNone(p.baseline(panels, "B"))
                with self.assertRaises(SystemExit):
                    p.baseline(panels, "A")

    def test_partitions_and_metrics(self):
        for n in (8, 12):
            groups = p.schedule(24, n)
            tasks = sorted(t for group in groups for t in group)
            self.assertTrue(all(groups))
            self.assertEqual((len(groups), len(tasks), len(set(tasks))), (24, 50, 50))
        panels, actual, a = {}, {}, {}
        for i, t in enumerate(tasks):
            rows = [dict(episode=j, seed=100000 + j, instruction=t) for j in range(20)]
            panels[t] = dict(accepted=rows, step_limit=100)
            a[t] = [j < (9 if i < 42 else 8) for j in range(20)]
            actual[t] = a[t].copy()
            actual[t][9] = True
        report = p.make_report(panels, 20, FAKE_SHA, set(tasks[:46]), a, actual, "A")
        self.assertEqual(report["overall"]["task_bootstrap_delta_pp_95"], [5., 5.])
        self.assertEqual(report["splits"]["seen"]["retained"], 410)
        self.assertEqual(report["splits"]["seen"]["net"], 46)
        self.assertEqual(report["splits"]["unseen"]["episodes"], 80)
        self.assertTrue(report["suggest_second_seed"])
        self.assertEqual(report["without_bounds_sensitive"]["episodes"], 960)
        self.assertEqual(report["bootstrap_draws"], 20000)
        self.assertNotIn("cv2", sys.modules)

    def test_local_archive(self):
        if ARCHIVE is None:
            self.skipTest("Private archive not supplied")
        panels, trained, a, b, geo1 = {}, set(), {}, {}, {}
        with ARCHIVE.open(newline="") as stream:
            for r in csv.DictReader(stream):
                t = r["task"]
                if r["split"] == "seen":
                    trained.add(t)
                panel = panels.setdefault(t, dict(accepted=[], step_limit=int(r["step_limit"])))
                panel["accepted"].append(dict(episode=int(r["episode"]), seed=int(r["seed"]), instruction=r["instruction"]))
                for name, data in (("A", a), ("B", b), ("Geo1", geo1)):
                    data.setdefault(t, []).append(r[name] == "1")
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.json"
            for count, sa, sb, sg in ((8, 189, 193, 193), (20, 440, 442, 452)):
                actual = {t: g[:count] for t, g in geo1.items()}
                report = p.make_report(panels, count, FAKE_SHA, trained, a, actual, "A")
                p.write_json(path, report)
                result = p.compare_b(path, ARCHIVE)
                self.assertEqual(result, p.make_report(panels, count, FAKE_SHA, trained, b, actual, "B"))
                self.assertEqual(report["overall"]["v3_success"], sa)
                self.assertEqual(result["overall"]["v3_success"], sb)
                self.assertEqual(result["overall"]["d1_success"], sg)
                if count == 20:
                    self.assertEqual(report["splits"]["seen"]["retained"], 357)
                    self.assertEqual(result["splits"]["seen"]["v3_success"], 406)
                report["pairing_sha256"] = "0" * 64
                p.write_json(path, report)
                with self.assertRaises(ValueError):
                    p.compare_b(path, ARCHIVE)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1].endswith(".csv"):
        ARCHIVE = Path(sys.argv.pop(1))
    unittest.main()
