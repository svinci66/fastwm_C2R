"""CPU regression for the staged D1 run. Optional argument: original V3 A step_010350.pt."""
import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from unittest.mock import patch

import numpy as np
import torch

from prepare import prepare, KIT, S

REPO = S.parents[1]


def check_schedule():
    from training.stream import BalancedBatches as Original
    from d1_stream import BalancedBatches

    pools = [[i] * (n * 12) for i, n in enumerate([45] * 43 + [44, 43, 40])]
    def batches(cls, rank, world, start=0):
        return iter(cls(pools, 64, rank, world, 17, start, 10350, dynamic_aug=True))

    eight = [batches(BalancedBatches, r, 8) for r in range(8)]
    four = [batches(Original, r, 4) for r in range(4)]
    matrix = np.zeros((46, 3), dtype=int)
    for step in range(10350):
        rows = [next(it) for it in eight]
        if step in (50, 1035, 3450, 6900, 10349):
            assert rows == [next(batches(BalancedBatches, r, 8, step)) for r in range(8)]
        packed = sum(rows, [])
        assert all(len(part) == 8 for part in rows)
        assert [x[:3] for x in packed] == [x for it in four for x in next(it)]
        assert sorted(x[3] for x in packed) == list(range(64 * step, 64 * step + 64))
        kinds = [0, 0, 0]
        for task, variant, epoch, slot in packed:
            kind = (0, 1, 1, 2)[slot % 4]
            assert (variant == 0) == (kind == 0)
            matrix[task, kind] += 1
            kinds[kind] += 1
        assert kinds == [16, 32, 16]
    assert (matrix == [3600, 7200, 3600]).all()
    print("D1 sampler matches V3 across 10,350 batches, 4x16 vs 8x8, totals", matrix.sum(0))


def preset(root):
    # Run the actual V3 CLI through launch_ddp, capturing the torchrun arguments only.
    work = root.parents[1]
    capture = work / "capture"
    capture.write_text('#!/bin/bash\nprintf "%s\\n" "$@" > "$WORK_DIR/args"\n')
    capture.chmod(0o755)
    (work / "activate.sh").write_text("")
    env = dict(WORK_DIR=str(work), SHARE_ROOT=str(work), PATH=os.environ["PATH"], NPROC_PER_NODE="8",
               CONFIG_PYTHON=sys.executable, VLM_WAM_FASTWAM_PYTHON=str(capture), EXTERNAL_BG_DIR=str(work),
               VLM_WAM_CONFIG=str(root / "code" / KIT / "config.yaml"), GLOBAL_BATCH="64", EXPECTED_TASKS="46")
    subprocess.run(["bash", "server_scripts/run_8gpu_train.sh", "v3", "--run_name", "mt_m1_50t_v3_d1",
                    "--seed", "17", "--checkpoint_every", "3450"], cwd=root / "code", env=env, check=True)
    args = (work / "args").read_text().splitlines()
    assert args[:5] == ["-m", "torch.distributed.run", "--standalone", "--nproc_per_node", "8"]
    import train_ddp
    with patch.object(sys, "argv", args[5:]):
        return train_ddp.options()


def training_smoke(root, reference):
    import d1_recipe as d1
    import train_ddp as tr
    from policy.inference import load_head
    from d1_augment import build_bank
    from d1_stream import CleanStream, BalancedBatches

    args, _, hp = preset(root)
    assert args.run_name == d1.NAME and args.gate_pos_weight == 2.0 and hp["checkpoint_every"] == 3450
    assert tr.learning_rate(518, 10350, hp) == .0003 and tr.learning_rate(10350, 10350, hp) == .000015
    data = REPO / KIT / "data_prepared"
    bank = root / "bank.npz"
    build_bank(data, bank)
    stream = CleanStream(data, bank_path=bank)
    samplers = [BalancedBatches(stream.indices, 64, i, 8, 17, 0, 1, dynamic_aug=True) for i in range(8)]
    counts = []
    for rank, sampler in enumerate(samplers):
        log = d1.ExposureLog(None, 0, rank)
        batch = next(iter(tr.DataLoader(stream, batch_sampler=sampler, collate_fn=tr.samples_as_list)))
        log.add(batch)
        counts.append(log.local)
    total = d1.validate_counts(sum(counts), 1)
    resumed = [d1.ExposureLog(total.tolist(), 1, r) for r in range(8)]
    assert torch.equal(sum(x.local for x in resumed), total)
    print("Real 64-example loader and resume counters:", total.sum(0).tolist())
    out = root / "training" / d1.NAME
    out.mkdir(parents=True)
    contract = {k: v for k, v in hp.items() if k != "checkpoint_every"}
    torch.manual_seed(17)
    keys = "mode refiner_channels ff_widths model_width num_blocks refiner_layers shallow_gate shallow_dim spatial_gate dual_shallow"
    head = tr.MultiTaskHead(**{k: hp[k] for k in keys.split()})
    initial = tr.state_digest(head)
    assert initial == d1.INITIAL and sum(p.numel() for p in head.parameters()) == 9929700
    if reference:
        dest = root.parent / "training/mt_m1_50t_v3/checkpoints/step_010350.pt"
        dest.parent.mkdir(parents=True)
        dest.symlink_to(Path(reference).resolve())
        base = d1.reference(root)
        contract.update({k: base[k] for k in ["tasks", "manifest_sha256", "frozen_assets_sha256", "external_textures_sha256"]})
        contract.update(steps=10350)
        (root / "qa.json").write_text(json.dumps(dict(recipe=d1.recipe(root))))
        d1.train_check(contract, initial, out, 8)
        print("V3 A configuration and initialization matched")
    else:
        contract["d1"] = d1.recipe(root)
    # A single CPU backward pass with synthetic encoded features and a real mask.
    ema = copy.deepcopy(head).requires_grad_(False)
    opt = torch.optim.AdamW(head.parameters(), lr=tr.learning_rate(1, 10350, hp))
    q = torch.randn(1, 241, 2560)
    shallow = torch.randn(1, 3, 16, 20, 1024)
    z, gate = head(q=q, shallow=shallow, shallow_early=shallow, return_gate_logits=True)
    mask = torch.from_numpy(batch[0]["foreground"])[None]
    loss = tr.foreground_loss(z, torch.zeros_like(z), mask) + .05 * tr.spatial_gate_loss(gate, mask)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
    opt.step()
    for a, b in zip(ema.parameters(), head.parameters(), strict=True):
        a.lerp_(b.detach(), 1 - 2/11)
    assert len(opt.state) == 91 and initial != tr.state_digest(ema) != tr.state_digest(head)
    path = tr.save_checkpoint(out, 1, head, opt, contract, ema, recovery=True, d1_counts=total.tolist())
    payload = torch.load(path, weights_only=True, map_location="cpu")
    assert payload["d1_counts"] == total.tolist() and payload["config"] == contract
    restored = load_head("MT-M1+", "cpu", path)
    assert tr.state_digest(restored) == tr.state_digest(ema)
    restored.load_state_dict(payload["raw_model"])
    assert tr.state_digest(restored) == tr.state_digest(head)
    opt.load_state_dict(payload["optimizer"])
    assert all(int(s["step"]) == 1 for s in opt.state.values())
    assert [tr.v4_save_kind(i, 10350, 3450) for i in (50, 1035, 3450, 6900, 10350)] == [
        "recovery", "recovery", "permanent", "permanent", "permanent"]
    print("D1 CPU head, original losses, optimizer, EMA and recovery passed")


if __name__ == "__main__":
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "runs/v3_d1_20261224_8gpu"
        root.mkdir(parents=True)
        shutil.copyfile(S / "files.sha256", root / "files.sha256")
        prepare(REPO, root)
        prepare(REPO, root)
        sys.path.insert(0, str(root / "code" / KIT))
        training_smoke(root, sys.argv[1] if len(sys.argv) > 1 else None)
        check_schedule()
