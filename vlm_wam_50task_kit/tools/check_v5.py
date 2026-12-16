"""Fast CPU checks for the V5 preflight, including four-process gradient reductions."""
import argparse
import copy
from datetime import timedelta
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel

from policy.inference import load_head
from policy.v5 import V5_CONFIG, V5Head, normalized_states
from probe_v5 import action_coverage, summarize
from train_ddp import state_digest
from training.stream import BalancedBatches
from training.v5 import (OFFSET, PLAN_STEPS, SEED, action_index, calibrate, frozen_digest, gradient_row, night_budget,
                         optimizer_for, state_activity, update)
from training.v5_action import ARMS, GRIPPERS, action_loss, clean_key


def check_objective():
    student = torch.zeros((32, 14))
    student[24:] = 100
    teacher = torch.zeros_like(student)
    assert action_loss(student, teacher) == 0
    student[:, ARMS] = 0.1
    assert math.isclose(float(action_loss(student, teacher)), 0.75 * 0.05, rel_tol=1e-5)
    student[:, ARMS] = 0
    student[:, GRIPPERS] = 0.1
    student.requires_grad_(True)
    loss = action_loss(student, teacher)
    assert math.isclose(float(loss), 0.25 * 0.05, rel_tol=1e-5)
    loss.backward()
    assert student.grad[24:].count_nonzero() == 0 and student.grad[:24, GRIPPERS].count_nonzero() == 48
    sample = dict(clean=np.zeros(2, np.uint8), state=np.zeros(14, np.float32), instruction="A")
    key = clean_key(sample)
    assert key == clean_key(dict(sample, views=np.ones(2)))
    assert key != clean_key(dict(sample, instruction="B"))
    assert key != clean_key(dict(sample, state=np.ones(14)))
    assert key != clean_key(dict(sample, clean=np.ones(2, np.uint8)))
    policy = SimpleNamespace(_normalize_state=lambda x: torch.from_numpy(x)[None] + 1,
                             model=SimpleNamespace(device="cpu", torch_dtype=torch.bfloat16))
    x = np.arange(28, dtype=np.float32).reshape(2, 14)
    assert torch.equal(normalized_states(policy, x), torch.tensor(x + 1).bfloat16())
    for bad in [np.zeros((1, 13)), np.full((1, 14), np.nan)]:
        try:
            normalized_states(policy, bad)
        except ValueError:
            continue
        raise AssertionError("Bad state accepted")


def check_schedule():
    assert [night_budget(t)["suggested_steps"] for t in (2, 2.5, 3, 4)] == [8280, 6900, 5520, None]
    assert night_budget(2, 6.5)["suggested_steps"] is None
    for rank in range(4):
        draws = [action_index(i, rank, 16) for i in range(300)]
        assert sorted(set(draws)) == list(range(16))
        assert draws[137:] == [action_index(i, rank, 16) for i in range(137, 300)]
    try:
        calibrate([dict(ratio=None)] * 32)
    except RuntimeError:
        return
    raise AssertionError("Invalid action gradients accepted")


def check_summary():
    # The BalancedBatches task and variant positions do not depend on per-task pool sizes.
    stream = SimpleNamespace(rows=[{"task": f"task_{i}"} for i in range(46)])
    reports = []
    for rank in range(4):
        coverage = {}
        for label, start, n in (("calibration", OFFSET + PLAN_STEPS, 32), ("updates", OFFSET, 130)):
            batches = BalancedBatches([[i] for i in range(46)], 64, rank, 4, SEED, start, start + n,
                                      dynamic_aug=True)
            picks = [action_index(step, rank, 16) for step in range(start, start + n)]
            coverage[label] = action_coverage(stream, batches, picks)
        reports.append(dict(action_coverage=coverage, gpu="cpu", timed_step_s=[2.0 + rank / 10] * 100,
                            measured_s=200 + rank * 10, capacity_gib=80, sampled_gpu_peak_gib=40,
                            cache=dict(clean_hits=400, clean_misses=1200, teacher_misses=100, text_misses=100),
                            initial_parity_max_abs=dict(teacher=0, student=0), init_s=5, calibration_s=20,
                            warmup_s=30, state_activity=dict(raw={"nonidentity_fraction": 0.5},
                                                            ema={"nonidentity_fraction": 0.4})))
    summary = summarize(reports, 100, {}, None, 13)
    assert summary["action_coverage"]["calibration"] == dict(tasks=45, samples=128, identity=36)
    assert summary["action_coverage"]["updates"] == dict(tasks=46, samples=520, identity=148)
    assert summary["seconds_per_step"] == 2.3 and summary["night_budget"]["suggested_steps"] == 8280
    assert summary["timed_cache_hit_fraction"]["clean"] == 0.25
    assert summarize(reports[:1], 100, {}, "short", 13)["night_budget"] is None


def check_head(path, tmp):
    torch.manual_seed(17)
    head = V5Head(load_head("MT-M1+", "cpu", path)).train()
    assert sum(p.numel() for p in head.parameters() if p.requires_grad) == 1198176
    assert sum(p.numel() for p in head.gain.parameters()) == 76224
    assert not head.parent.base.training
    assert not head.parent.shallow_gate_proj.training
    before = frozen_digest(head)
    inputs = dict(q=torch.randn(2, 241, 2560), shallow=torch.randn(2, 3, 16, 20, 1024),
                  shallow_early=torch.randn(2, 3, 16, 20, 1024))
    states = torch.randn(2, 14)
    assert state_activity(head, states)["nonidentity_fraction"] == 0
    with torch.no_grad():
        baseline = head.parent(**inputs)
    z = head(**inputs, state=states)
    assert torch.equal(baseline, z)
    row = gradient_row(head, z.float().square().mean(), z.float().mean())
    assert row["gain_action_grad"] > 0 and row["refiner_action_grad"] > 0
    assert all(p.grad is None for p in head.parameters())
    ema = copy.deepcopy(head).requires_grad_(False).eval()
    optimizer = optimizer_for(head)
    z = head(**inputs, state=states).float()
    update(head, ema, optimizer, 1, z.square().mean(), z.mean(), 0.1)
    assert frozen_digest(head) == before
    assert float(head.gain[-1].weight.detach().norm()) > 0
    assert state_digest(head) != state_digest(ema)
    assert math.isclose(optimizer.param_groups[1]["lr"] / optimizer.param_groups[0]["lr"], 10)
    with torch.no_grad():
        # Make the state effect large enough to be observable after BF16 rounding.
        head.gain[-1].weight.mul_(10000.0)
        assert state_activity(head, states)["different_after_state_roll"] > 0
        pred = head(**inputs, state=states)
        assert not torch.equal(pred, head(**inputs, state=states.flip(0)))
    config = torch.load(path, map_location="cpu", weights_only=True)["config"]
    dest = tmp / "candidate.pt"
    torch.save(dict(model=head.state_dict(), config={**config, **V5_CONFIG}), dest)
    restored = load_head("MT-M1+", "cpu", dest)
    assert restored.requires_state and not any(p.requires_grad for p in restored.parameters())
    assert torch.equal(restored(**inputs, state=states), pred)


class TinyHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.parent = nn.Module()
        self.parent.shallow_out = nn.Linear(2, 1, bias=False)
        self.parent.refiner = nn.Module()
        self.parent.refiner.head = nn.Linear(1, 1, bias=False)
        self.gain = nn.Sequential(nn.Linear(1, 1, bias=False))

    def forward(self, sign):
        v, w = self.parent.shallow_out.weight[0]
        aux = (self.gain[-1].weight + self.parent.refiner.head.weight).sum()
        return v + 2 * sign * w, -0.5 * v + 2 * sign * w + 0.01 * aux


def check_distributed(rank, rendezvous):
    torch.set_num_threads(1)
    torch.manual_seed(17)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=4, timeout=timedelta(seconds=45))
    try:
        head = TinyHead()
        sign = (-1) ** rank
        # Second coordinate cancels only after all-reduce. Averaging local norms would be wrong.
        row = gradient_row(head, *head(sign))
        assert row["visual_grad"] == 1 and row["action_grad"] == 0.5 and row["cosine"] == -1
        assert calibrate([row] * 32)["action_weight"] == 0.4
        ema = copy.deepcopy(head).requires_grad_(False)
        ddp = DistributedDataParallel(head)
        optimizer = optimizer_for(head)
        update(head, ema, optimizer, 1, *ddp(sign), 0.4)
        torch.testing.assert_close(head.parent.shallow_out.weight.grad, torch.tensor([[0.8, 0.0]]))
        hashes = [None] * 4
        dist.all_gather_object(hashes, (state_digest(head), state_digest(ema)))
        assert len(set(hashes)) == 1
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    check_objective()
    check_schedule()
    check_summary()
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        check_head(args.parent, tmp)
        print("V5 initial identity, state effect, freeze, optimizer, reload, action loss and budget passed.")
        torch.multiprocessing.spawn(check_distributed, args=((tmp / "gloo").as_uri(),), nprocs=4)
        print("Four-rank Gloo gradient reduction, calibration and DDP/EMA update passed.")
