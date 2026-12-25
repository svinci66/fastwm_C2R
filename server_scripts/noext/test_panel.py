"""CPU regression. Optionally replay historical Geo1 as a stand-in candidate from paired.csv."""
import csv
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import panel as p

ARCHIVE = None
SHA = "a" * 64


class PanelTests(unittest.TestCase):
    def test_prefix_and_split(self):
        for remaining in (8, 12):
            groups = p.base.schedule(24, remaining)
            tasks = sorted(t for g in groups for t in g)
            self.assertTrue(all(groups))
            self.assertEqual((len(groups), len(tasks), len(set(tasks))), (24, 50, 50))
        panels, reference, actual = {}, {}, {}
        for i, task in enumerate(tasks):
            rows = [dict(episode=j, seed=100000+j, instruction=task) for j in range(20)]
            panels[task] = dict(accepted=rows, step_limit=100)
            reference[task] = [j < (9 if i < 42 else 8) for j in range(20)]
            actual[task] = reference[task].copy()
            actual[task][9] = True

        def read_panel(root, sha, panels, count):
            return {t: flags[:count] for t, flags in actual.items()}

        with TemporaryDirectory() as tmp, patch.object(p, "S", Path(tmp)), \
                patch.object(p, "NEW", Path(tmp) / "test.pt"), redirect_stdout(StringIO()), \
                patch.object(p.base, "read_panel", read_panel), \
                patch.object(p.base, "baseline", return_value=reference) as baseline:
            p.torch.save({"config": {"tasks": tasks[:46]}}, p.NEW)
            for n in (8, 20):
                p.compare(panels, n, SHA)
                baseline.assert_called_with(panels)
            preview = p.base.read(p.S / p.PREVIEW)
            report = p.base.read(p.S / p.FULL)
            self.assertEqual(preview["overall"]["net"], 0)
            self.assertEqual(report["overall"]["task_bootstrap_delta_pp_95"], [5., 5.])
            self.assertEqual(report["splits"]["seen"]["retained"], 410)
            self.assertEqual(report["splits"]["unseen"]["episodes"], 80)
            self.assertEqual(report["without_bounds_sensitive"]["episodes"], 960)
            self.assertEqual(report["tasks"][tasks[0]]["gained_seeds"], [100009])
            self.assertEqual(report["noext_sha256"], SHA)
            self.assertNotIn("suggest_second_seed", report)
            self.assertNotIn('"d1_', json.dumps(report))
            self.assertNotIn("cv2", sys.modules)
            self.assertEqual(len(list(p.S.glob("*.json"))), 2)
            actual[tasks[0]][0] = False
            with self.assertRaisesRegex(ValueError, p.PREVIEW):
                p.compare(panels, 20, SHA)

    def test_archive(self):
        if ARCHIVE is None:
            self.skipTest("Private historical CSV not supplied")
        panels, trained, reference, geo = {}, set(), {}, {}
        with ARCHIVE.open(newline="") as f:
            for row in csv.DictReader(f):
                task = row["task"]
                if row["split"] == "seen":
                    trained.add(task)
                panel = panels.setdefault(task, dict(accepted=[], step_limit=int(row["step_limit"])))
                panel["accepted"].append(dict(episode=int(row["episode"]), seed=int(row["seed"]),
                                              instruction=row["instruction"]))
                reference.setdefault(task, []).append(row["A"] == "1")
                geo.setdefault(task, []).append(row["Geo1"] == "1")
        p.base.verify_bits(reference, p.base.V3_BITS)
        for n, before, after in [(8, 189, 193), (20, 440, 452)]:
            actual = {t: flags[:n] for t, flags in geo.items()}
            report = p.make_report(panels, n, SHA, trained, reference, actual)
            self.assertEqual(report["overall"]["v3_success"], before)
            self.assertEqual(report["overall"]["noext_success"], after)
            self.assertEqual(report["overall"]["noext_rate"], after / (n * 50))
            self.assertEqual(report["splits"]["seen"]["episodes"], 46 * n)
            self.assertEqual(report["splits"]["unseen"]["episodes"], 4 * n)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1].endswith(".csv"):
        ARCHIVE = Path(sys.argv.pop(1))
    unittest.main()
