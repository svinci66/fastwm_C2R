"""CPU checks for shared initialization, restart, ordered data and accumulation."""
import contextlib
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train
from train import state


class ToyHead(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.factor = torch.nn.Parameter(torch.tensor(0.7))
        self.unsynced = 0

    def no_sync(self):
        self.unsynced += 1
        return contextlib.nullcontext()

    def forward(self, q, shallow, shallow_early):
        return self.factor * q, self.factor * (shallow + shallow_early)


class TrainTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_missing_opencv_only_allows_cpu_checks(self):
        code = """
import sys
from unittest.mock import patch
class NoGL:
    def find_spec(self, fullname, path, target=None):
        if fullname == "cv2":
            raise ImportError("libGL.so.1: cannot open shared object file")
sys.meta_path.insert(0, NoGL())
import train
assert "cv2" not in sys.modules
import tempfile
with tempfile.TemporaryDirectory() as tmp:
    (train.Path(tmp) / "manifest.jsonl").write_text('{"split":"holdout"}')
    assert train.records(tmp, "holdout") == [{"split":"holdout"}]
train.initialized("Rz")
with patch.object(train, "recipe", return_value={"manifest_sha256":"invalid"}), patch.object(
    train, "file_digest", return_value="changed"
):
    try:
        train.preflight(dict(prepared_dir=train.HERE, external_bg_dir=None), None)
    except ValueError as e:
        assert "archived V3 manifest" in str(e)
    else:
        raise AssertionError("Invalid manifest should be rejected")
for call in (lambda: train.smoke(None, None, None), lambda: train.fit(None, None, None, None)):
    try:
        call()
    except RuntimeError as e:
        assert "libGL" in str(e)
    else:
        raise AssertionError("OpenCV is required for real augmentation")
"""
        subprocess.run([sys.executable, "-B", "-c", code], cwd=train.HERE, check=True)

    def test_seeds(self):
        decoder = set()
        rng = []
        for arm in train.ARMS:
            head = train.initialized(arm)
            self.assertEqual(train.state_digest(head.shared), train.A_INIT)
            if head.decoder is not None:
                decoder.add(train.state_digest(head.decoder))
            rng.append(torch.rand(3))
        self.assertEqual(len(decoder), 1)
        self.assertTrue(all(torch.equal(value, rng[0]) for value in rng[1:]))

    def test_schedule_resume(self):
        pools = [[2*i, 2*i+1] for i in range(46)]

        def batches(rank, world, start):
            return list(train.BalancedBatches(pools, 64, rank, world, 17, start, 25, dynamic_aug=True))

        ranks = [batches(rank, 8, 0) for rank in range(8)]
        for i, batch in enumerate(batches(0, 1, 0)):
            self.assertEqual(sum((s[i] for s in ranks), []), batch)
            self.assertEqual(sum(v == 0 for _, v, _ in batch), 16)
        for rank in range(8):
            self.assertEqual(ranks[rank][12:], batches(rank, 8, 12))
        self.assertGreater(max(e for _, v, e in ranks[0][-1]), 0)

    def test_input_hash_responds_to_order_augmentation_and_supervision(self):
        stream = state.TrackedStream.__new__(state.TrackedStream)
        stream.rows = [dict(task="a", file_sha256="test")]
        sample = dict(instruction="lift", views=np.zeros(4), clean=np.zeros(4),
                      foreground=np.zeros(4), variant=1)

        def load(item=(0, 1, 0), **changes):
            with patch.object(state.CleanStream, "__getitem__", return_value=sample | changes):
                return stream[item]

        baseline = load()
        for x in (load((0, 1, 1)), load(instruction="move"), load(views=np.ones(4)),
                  load(clean=np.ones(4)), load(foreground=np.ones(4))):
            self.assertNotEqual(baseline["digest"], x["digest"])
            self.assertNotEqual(state.advance(state.empty_stream(), [x, baseline]),
                                state.advance(state.empty_stream(), [baseline, x]))

    def test_real_holdout_augmentation_restart(self):
        # Two temporary workers after the restart should reproduce actual V3 bytes.
        paths = train.load_config()["paths"]
        root = paths["prepared_dir"]
        if train._CV_ERROR or not (root / "manifest.jsonl").is_file():
            self.skipTest("Requires OpenCV and a prepared Clean holdout")
        rows = train.records(root, "holdout")[:8]
        self.assertEqual(len(rows), 8)

        def segment(history, start, end, workers):
            stream = state.TrackedStream.__new__(state.TrackedStream)
            stream.root = root
            stream.background = paths["external_bg_dir"]
            stream.aug_profile = "v3"
            stream.rows = rows
            sampler = train.BalancedBatches([list(range(8))], 64, 0, 8, 17, start, end, dynamic_aug=True)
            loader = train.DataLoader(stream, batch_sampler=sampler, collate_fn=train.samples_as_list,
                                      num_workers=workers, multiprocessing_context="spawn" if workers else None)
            for samples in loader:
                history = state.advance(history, samples)
            return history

        full = segment(state.empty_stream(), 0, 4, 0)
        partial = segment(state.empty_stream(), 0, 2, 0)
        self.assertEqual(full, segment(partial, 2, 4, 2))

    def test_global_counts_and_cross_arm_trace(self):
        tasks = [f"t{i}" for i in range(46)]
        ranks = [dict(digest="a"*64, identity_by_task=dict.fromkeys(tasks, 450), counts=dict.fromkeys(tasks, 1800)) for _ in range(8)]
        trace = state.summary(ranks, tasks, 10350)
        self.assertEqual((trace["identity"], trace["augmented"]), (165600, 496800))
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            for arm in train.ARMS:
                (out / arm).mkdir()
                state.verify_trace(out / arm, arm, trace)
            ranks[-1]["digest"] = "b"*64
            with self.assertRaises(ValueError):
                state.verify_trace(out / "Rz", "Rz", state.summary(ranks, tasks, 10350))
        ranks[-1]["counts"].update(t1=1799, t2=1801)
        with self.assertRaises(ValueError):
            state.summary(ranks, tasks, 10350)

    def test_accumulation_and_predictor_contract(self):
        torch.manual_seed(17)
        inputs = dict(q=torch.rand(8, 48, 1, 24, 20), shallow=torch.rand(8, 1, 24, 20),
                      shallow_early=torch.rand(8, 1, 24, 20))
        args = (torch.rand_like(inputs["q"]), torch.rand(8, 24, 20), [{}] * 8, None)
        full = ToyHead()
        metrics = train.backward_batch(full, "L", inputs, *args, 8)
        for micro in (1, 2, 4):
            small = ToyHead()
            actual = train.backward_batch(small, "L", inputs, *args, micro)
            torch.testing.assert_close(small.factor.grad, full.factor.grad)
            torch.testing.assert_close(actual, metrics)
            self.assertEqual(small.unsynced, 8 // micro - 1)
        with self.assertRaises(ValueError):
            train.objective(full, "L", dict(**inputs, clean=inputs["q"]), *args)
        with self.assertRaises(ValueError):
            train.backward_batch(full, "L", inputs, *args, 3)

    def test_actual_update_after_round_trip(self):
        config = dict(steps=3, arm="L", world=1, lr=3e-4, final_lr=1.5e-5, warmup_fraction=.05,
                      grad_clip=1., weight_decay=.01, ema_decay=.999)
        model = torch.nn.Linear(5, 2)
        ema = copy.deepcopy(model).requires_grad_(False)
        optimizer = train.adam(model, config)

        def step(index, model, ema, optimizer):
            optimizer.zero_grad(set_to_none=True)
            model(torch.arange(5).float() + index).square().mean().backward()
            train.update(model, ema, optimizer, config, index)

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            history = dict(digest="a"*64, counts=dict(a=64), identity_by_task=dict(a=16))
            step(1, model, ema, optimizer)
            state.checkpoint(out, config, 1, model, ema, optimizer, [history])
            other = torch.nn.Linear(5, 2)
            other_ema = copy.deepcopy(other).requires_grad_(False)
            opt = train.adam(other, config)
            with self.assertRaises(ValueError):
                state.restore(out, dict(config, arm="Rz"), other, other_ema, opt, 0)
            self.assertEqual(state.restore(out, config, other, other_ema, opt, 0), (1, history))
            for i in (2, 3):
                step(i, model, ema, optimizer)
                step(i, other, other_ema, opt)
                self.assertEqual(train.state_digest(model), train.state_digest(other))
                self.assertEqual(train.state_digest(ema), train.state_digest(other_ema))
                state.checkpoint(out, config, i, other, other_ema, opt, [history])
            with self.assertRaises(FileExistsError):
                state.checkpoint(out, config, 2, other, other_ema, opt, [history])
            info = json.loads((out / "latest.json").read_text())
            path = out / info["file"]
            self.assertEqual(path.name, "step_000003.pt")
            final = torch.load(path, weights_only=True, map_location="cpu")
            self.assertTrue(torch.equal(final["model"]["weight"], ema.weight))
            self.assertTrue(torch.equal(final["raw_model"]["weight"], model.weight))
            path.write_bytes(b"corrupt")
            with self.assertRaises(ValueError):
                state.restore(out, config, other, other_ema, opt, 0)

    def test_preflight_registration(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan = dict(run=root.name, micro=2, A_is_L=False, training=dict(world=8, qwen_batch=8))
            (root / "plan.json").write_text(json.dumps(plan))
            (root / "training_inputs.json").write_text('{"seed": 17}')
            train.verify_registration(root, {"seed": 17}, 2)
            with self.assertRaises(ValueError):
                train.verify_registration(root, {"seed": 17}, 1)
            with self.assertRaises(ValueError):
                train.verify_registration(root, {"seed": 23}, 2)

    def test_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            train.locked_contract(out / "L", {"micro": 2}, "L")
            train.locked_contract(out / "Rz", {"micro": 2}, "Rz")
            with self.assertRaises(ValueError):
                train.locked_contract(out / "Rp", {"micro": 1}, "Rp")


if __name__ == "__main__":
    unittest.main()
