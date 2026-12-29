"""Resume a synthetic V3-only Clean run at the observed 398/400 boundary."""
from contextlib import redirect_stdout
from io import StringIO
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import launch
import paired
import report


SKILLET = "place_bread_skillet"


def extend_panel(out, panel, count, *unused):
    # Keep the logged gap at seed 100013. The following seed is synthetic.
    offsets = (0, 4, 5, 6, 8, 11, 13, 14)
    while len(panel["accepted"]) < count:
        seed = panel["next_seed"]
        panel["next_seed"] += 1
        if panel["task"] == SKILLET and seed - paired.START < 15 and seed - paired.START not in offsets:
            panel["rejected"].append(dict(seed=seed, reason="expert_failed"))
            continue
        panel["accepted"].append(dict(episode=len(panel["accepted"]), seed=seed,
                                      scene={}, instruction=f"Test {seed}."))
    paired.seal(out / "panel" / f"{panel['task']}.json", panel)


class TestResumePanel(unittest.TestCase):
    def test_v3_only_398_to_400_to_1000(self):
        with TemporaryDirectory() as root, patch.object(os, "fsync"), redirect_stdout(StringIO()):
            out = Path(root)
            plan = dict(v3_only=True, limits=dict.fromkeys(report.official_clean(), 24), language={},
                        sources=dict(launch.V3_6EE2F22))
            plan_id = paired.digest_object(plan)
            launch.save_plan(out, plan)
            result = dict(success=False, controls=24, chunks=1, attempts=1, first_chunk_sha256="00"*32,
                          initial=dict(rgb_sha256="11"*32, actors_sha256="22"*32, articulations_sha256="33"*32,
                                       state=[0.]*14, table_xy=[0., 0.], table_z=0., clutter=[]))
            for task, limit in plan["limits"].items():
                panel = paired.panel_for(out, task, plan_id)
                extend_panel(out, panel, 8)
                for row in panel["accepted"][:6 if task == SKILLET else 8]:
                    meta = paired.metadata(panel, row, limit, v3_only=True)
                    paired.seal(paired.pair_path(out, task, row, True), dict(metadata=meta, v3=result))

            current = dict(plan, sources={p: launch.file_sha256(Path(p)) for p in launch.V3_6EE2F22})
            self.assertNotEqual(plan, current)
            self.assertEqual(launch.resolve_plan(out, current, preflight=True), plan)
            self.assertFalse((out / "v3_resume.json").exists())
            self.assertEqual(launch.resolve_plan(out, current), plan)
            self.assertEqual(paired.read(out / "plan.json"), plan)
            self.assertEqual(paired.read(out / "v3_resume.json")["active_plan"], current)
            rows, pending = launch.audit(out, plan, 8, repair=False)
            self.assertEqual((len(rows), pending), (398, [SKILLET]))
            with self.assertRaises(ValueError):
                report.write_v3_report(out, rows, 8)
            cfg = dict(paths=dict(robotwin_root=out, description_root=out))
            with patch.object(paired, "load_config", return_value=cfg), patch.object(os, "chdir"), \
                    patch.object(sys, "path", sys.path.copy()), patch.object(paired, "clean_config"), \
                    patch.object(paired.run, "load_language", return_value=(None, {})), \
                    patch.object(paired, "screen", extend_panel), patch.object(paired.gc, "collect"), \
                    patch.object(paired.torch.cuda, "get_device_name", return_value="fake"), \
                    patch.object(paired, "FrozenPolicy") as frozen, patch.object(paired, "rollout", return_value=result) as roll, \
                    patch.object(paired.importlib, "import_module", return_value=Mock()):
                frozen.return_value.__enter__.return_value = Mock(policy=Mock(**paired.CONTROL))
                for count, stem in ((8, report.V3_PREVIEW), (20, report.V3_FULL)):
                    previous = {p: p.stat().st_ino for p in (out / "episodes").glob("*/*.json")}
                    _, tasks = launch.audit(out, plan, count)
                    for task in tasks:
                        paired.worker(out, "fake.pt", plan, task, count)
                    rows, pending = launch.audit(out, plan, count)
                    self.assertEqual((len(rows), pending), (50 * count, []))
                    self.assertEqual(roll.call_count, len(rows) - 398)
                    self.assertTrue(all(p.stat().st_ino == inode for p, inode in previous.items()))
                    self.assertFalse((out / "pairs").exists())
                    report.write_v3_report(out, rows, count)
                    summary = paired.read(out / f"{stem}.json")
                    self.assertEqual(summary["overall"]["episodes"], 50 * count)
                    self.assertFalse(summary["paired"])
                self.assertEqual([c.args[4]["seed"] for c in roll.call_args_list[:2]], [100013, 100014])
                self.assertTrue(all(c.args[1] == "v3" for c in roll.call_args_list))


if __name__ == "__main__":
    unittest.main()
