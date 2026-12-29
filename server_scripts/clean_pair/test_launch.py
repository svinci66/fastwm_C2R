"""CPU checks for V3-only startup, shared-volume recovery and resuming a panel."""
from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import launch
import paired


class TestLaunch(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.plan = dict(v3_only=True, limits={"open_laptop": 700}, language={})
        self.filename = self.out / "plan.json"

    def test_empty_plan_recovered_only_before_work(self):
        self.filename.write_bytes(b"")
        with patch.object(paired.time, "sleep"), redirect_stdout(StringIO()):
            launch.save_plan(self.out, self.plan)
        backup, = self.out.glob("plan.invalid.*")
        self.assertEqual(backup.read_bytes(), b"")
        self.assertEqual(paired.read(self.filename), self.plan)
        launch.save_plan(self.out, self.plan)
        with self.assertRaisesRegex(ValueError, "Changed inputs"):
            launch.save_plan(self.out, dict(self.plan, v3_only=False))
        (self.out / "episodes").mkdir()
        self.filename.write_bytes(b"{")
        with patch.object(paired.time, "sleep"), self.assertRaisesRegex(ValueError, "Preserved"):
            launch.save_plan(self.out, self.plan)
        self.assertEqual(self.filename.read_bytes(), b"{")

    def test_transient_empty_read(self):
        path = Mock()
        path.read_text.side_effect = ["", json.dumps(self.plan)]
        with patch.object(paired.time, "sleep") as sleep:
            self.assertEqual(paired.read(path), self.plan)
            sleep.assert_called_once()

    def test_only_a_verified_predecessor_can_resume(self):
        sources = dict(launch.V3_6EE2F22, simulator="original")
        old = dict(self.plan, sources=sources)
        panel = paired.panel_for(self.out, "open_laptop", paired.digest_object(old))
        paired.seal(self.out / "panel/open_laptop.json", panel)
        self.filename.write_bytes(b"")
        current = dict(self.plan, sources={**dict.fromkeys(launch.V3_6EE2F22, "updated"), "simulator": "original"})
        with patch.object(paired.time, "sleep"), redirect_stdout(StringIO()):
            self.assertEqual(launch.resolve_plan(self.out, current), old)
            self.assertEqual(self.filename.read_bytes(), b"")
            for change in (dict(language={"changed": 1}), dict(sources=dict(sources, simulator="changed")),
                           dict(limits={"open_laptop": 450})):
                with self.assertRaisesRegex(ValueError, "Incompatible"):
                    launch.resolve_plan(self.out, dict(current, **change))
            with self.assertRaisesRegex(ValueError, "implementation"):
                launch.resolve_plan(self.out, dict(current, sources=sources))
        paired.write_json(self.filename, current)
        with self.assertRaisesRegex(ValueError, "disagree"):
            launch.resolve_plan(self.out, current)

    def test_v3_only_defer_one_reset_and_resume(self):
        p = paired.panel_for(self.out, "open_laptop", paired.digest_object(self.plan))
        for i in range(2):
            p["accepted"].append(dict(episode=i, seed=paired.START+i, instruction="Open it.", scene={}))
        p["next_seed"] += 2
        paired.seal(self.out / "panel/open_laptop.json", p)
        cfg = dict(paths=dict(robotwin_root=self.out, description_root=self.out))
        policy = Mock(policy=Mock(**paired.CONTROL))
        result = dict(success=True, controls=15, chunks=1, attempts=1, first_chunk_sha256="00"*32,
                      initial=dict(rgb_sha256="11"*32, actors_sha256="22"*32, articulations_sha256="33"*32,
                                   state=[0.]*14, table_xy=[0., 0.], table_z=0., clutter=[]))
        with patch.object(paired, "load_config", return_value=cfg), patch.object(os, "chdir"), \
                patch.object(sys, "path", sys.path.copy()), patch.object(paired, "clean_config"), \
                patch.object(paired.run, "load_language", return_value=(None, {})), \
                patch.object(paired, "screen"), patch.object(paired.torch.cuda, "get_device_name", return_value="fake"), \
                patch.object(paired, "FrozenPolicy") as frozen, patch.object(paired, "rollout", return_value=result) as roll, \
                patch.object(paired.importlib, "import_module", return_value=Mock()), redirect_stdout(StringIO()):
            frozen.return_value.__enter__.return_value = policy
            roll.side_effect = [paired.ResetError("expert failed"), result, result]
            with self.assertRaisesRegex(paired.ResetError, "100000"):
                paired.worker(self.out, "ckpt", self.plan, "open_laptop", 2)
            rows, pending = launch.audit(self.out, self.plan, 2)
            self.assertEqual([r["seed"] for r in rows], [100001])
            self.assertEqual(pending, ["open_laptop"])
            paired.worker(self.out, "ckpt", self.plan, "open_laptop", 2)
            paired.worker(self.out, "ckpt", self.plan, "open_laptop", 2)
            self.assertEqual(frozen.call_count, 2)
            self.assertEqual([(c.args[1], c.args[4]["episode"], c.args[-1]) for c in roll.call_args_list],
                             [("v3", 0, None), ("v3", 1, None), ("v3", 0, None)])
            self.assertTrue(all(c.kwargs["v3_only"] for c in roll.call_args_list))
        rows, pending = launch.audit(self.out, self.plan, 2)
        self.assertEqual(pending, [])
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(r["v3"] and "native" not in r for r in rows))
        self.assertFalse((self.out / "pairs").exists())

    def test_shell_entry_passes_mode_to_both_containers(self):
        scripts = self.out / "repo/server_scripts"
        scripts.mkdir(parents=True)
        for f in ("run_clean_pair_8gpu.sh", "run_clean_v3_8gpu.sh"):
            shutil.copy(launch.HERE.parent / f, scripts / f)
        (scripts / "bootstrap_container.py").write_text("print('GPU bootstrap')\n")
        (self.out / "activate.sh").write_text('export VLM_WAM_FASTWAM_PYTHON=/bin/echo\n')
        for args in (["--preflight"], []):
            log = subprocess.check_output(["bash", str(scripts / "run_clean_v3_8gpu.sh"), *args], text=True)
            self.assertEqual("GPU bootstrap" in log, not args)
            self.assertIn("clean_v3_only_20261228_8gpu", log)
            self.assertIn("launch.py --v3-only" + (" --preflight" if args else ""), log)
        self.assertFalse((self.out / "runs/clean_native_vs_v3_20261228_8gpu").exists())


if __name__ == "__main__":
    unittest.main()
