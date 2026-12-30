"""Exercise the entry-point barriers without starting a job."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parents[1] / "vlm_wam_50task_kit")]

import launch
import preflight
import timing


class Launcher(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_lock_and_replay_excludes_development(self):
        spec = dict(run="test")
        used = {730000, 730001}
        plan = launch.register(self.root, spec, {"click_bell": [730004]}, used)
        self.assertEqual(plan["excluded"]["click_bell"], [730000, 730001, 730004])
        self.assertEqual(launch.register(self.root, spec, {}, used), plan)
        with self.assertRaises(ValueError):
            launch.register(self.root, spec, {}, {730005})
        with self.assertRaises(ValueError):
            launch.register(self.root, dict(run="wrong"), {}, used)

    def test_renderer_error_survives_abnormal_exit(self):
        def crash(*args, **kwargs):
            kwargs["log"].write_text("OIDN Error: invalid handle")
            raise subprocess.CalledProcessError(1, ["test"])

        with patch.object(launch, "run", crash), self.assertRaisesRegex(RuntimeError, "OIDN"):
            launch.dispatch(self.root, dict(workers_per_gpu=1), [("clean", "click_bell")], 1, [], ["0"])
        marker = self.root / "invalid_render.json"
        self.assertTrue(marker.exists())
        marker.unlink()  # simulate parent killed before publishing its marker
        with self.assertRaises(RuntimeError):
            launch.validate_render(self.root, readonly=True)
        self.assertFalse(marker.exists())

    def test_background_content_and_contiguous_names(self):
        with self.assertRaises(ValueError):
            preflight.background_identity(self.root)
        path = self.root / "0.png"
        path.write_bytes(b"first")
        old = preflight.background_identity(self.root)
        path.write_bytes(b"second")
        self.assertNotEqual(old, preflight.background_identity(self.root))
        path.rename(self.root / "1.png")
        with self.assertRaises(ValueError):
            preflight.background_identity(self.root)

    def test_recheck_smoke(self):
        inputs = dict(frozen_assets_sha256={"vae": "v"}, shared_init_sha256="s", decoder_init_sha256="d")
        check = dict(**inputs, max_clean_encoding_error=0, row=dict(split="holdout"), arms={})
        check["rank_batch"] = dict(samples=8, micro=2, arms={
            a: dict(rec=1., gate=.2, grad_norm=.9) for a in launch.RGB})
        for arm in launch.RGB:
            check["arms"][arm] = dict(vae_grad_tensors=0, qwen_grad_tensors=0,
                trainable_parameters=9929700 if arm == "L" else 10028496,
                shared_grad=1., prediction_grad=1., decoder_grad=2., decoder_init_sha256="d",
                resume=dict(fixed_gradient_replay=True))
        launch.check_gradients(check, inputs)
        with self.assertRaises(ValueError):
            launch.check_gradients(check, inputs, 1)
        for invalid in (0., float("nan"), float("inf")):
            check["arms"]["Rz"]["decoder_grad"] = invalid
            with self.assertRaises(ValueError):
                launch.check_gradients(check, inputs)

    def test_timing_table_and_weights(self):
        rows = []
        plans = dict(size=20)
        obs_id = timing.sample_id(rows)
        arms = ["N", "A"]
        digests = timing._weights(self.root, plans, arms)
        for arm in arms:
            raw = [dict(e2e_ms=i) for i in range(1, 201)]
            summary = timing.percentiles(raw)
            record = dict(arm=arm, observations=obs_id, hardware="gpu", weight=digests[arm],
                          plan=launch.digest_object(plans), warmup=20, raw=raw, profiles=raw, n=200,
                          e2e=summary["e2e_ms"], stages=summary, main_peak_bytes=9,
                          qwen_peak_bytes=int(arm == "A"), sum_peak_bytes=9+int(arm == "A"))
            launch.seal(self.root / f"{arm}.json", record)
        with patch.object(timing, "starts", return_value=rows):
            table = timing.table(self.root, plans, self.root, arms)
            self.assertEqual(table[0]["p50_ms"], 100.5)
            self.assertEqual(table[1]["sum_peak_bytes"], 10)
            record["hardware"] = "different"
            launch.seal(self.root / "A.json", record)
            with self.assertRaises(ValueError):
                timing.table(self.root, plans, self.root, arms)


if __name__ == "__main__":
    unittest.main()
