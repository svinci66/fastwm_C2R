"""CPU checks of the exact staged NoExt command, sampler, renderer and recovery."""
import argparse
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from prepare import KIT, REPO, prepare


def preset(root):
    """Capture torchrun after launch_ddp.sh has read a deliberately contaminated site config."""
    import train_ddp

    work = root.parents[1]
    capture = work / "capture"
    capture.write_text("""#!/usr/bin/env bash
set -eu
[[ -z "${EXTERNAL_BG_DIR+x}" && "$VLM_WAM_EXTERNAL_BG_DIR" == "" && "$VLM_WAM_FEATURE_CACHE_DIR" == "" ]]
printf '%s\\n' "$@"
""")
    capture.chmod(0o755)
    site = work / "site.yaml"
    site.write_text("paths:\n  external_bg_dir: /unwanted\n  feature_cache_dir: /old_cache\n")
    env = dict(PATH=os.environ["PATH"], CONFIG_PYTHON=sys.executable, NPROC_PER_NODE="8",
               VLM_WAM_CONFIG=str(site), VLM_WAM_FASTWAM_PYTHON=str(capture),
               VLM_WAM_OUTPUT_DIR=str(root), VLM_WAM_PREPARED_DIR=str(root.parent / "prepared"),
               EXTERNAL_BG_DIR="/unwanted", VLM_WAM_EXTERNAL_BG_DIR="/unwanted",
               VLM_WAM_FEATURE_CACHE_DIR="/unwanted")
    args = subprocess.check_output(["bash", str(root / "train.sh")], text=True, env=env).splitlines()
    assert args[:5] == ["-m", "torch.distributed.run", "--standalone", "--nproc_per_node", "8"]
    assert "--external_bg_dir" not in args and "--init_head" not in args
    env.update(VLM_WAM_EXTERNAL_BG_DIR="", VLM_WAM_FEATURE_CACHE_DIR="")
    with patch.dict(os.environ, env, clear=True), patch.object(sys, "argv", args[5:]):
        return train_ddp.options()


def schedule(pools):
    from training.stream import BalancedBatches

    def batches(rank, world, start=0):
        return iter(BalancedBatches(pools, 64, rank, world, 17, start, 10350, dynamic_aug=True))

    four = [batches(r, 4) for r in range(4)]
    eight = [batches(r, 8) for r in range(8)]
    by_task = {i: t for t, pool in enumerate(pools) for i in pool}
    totals = np.zeros((46, 2), dtype=int)
    for step in range(10350):
        rows = [next(it) for it in eight]
        assert all(len(part) == 8 for part in rows)
        if step in (50, 1035, 3450, 6900, 10349):
            assert rows == [next(batches(r, 8, step)) for r in range(8)]
        packed = sum(rows, [])
        assert packed == [key for it in four for key in next(it)]
        assert sum(v == 0 for i, v, epoch in packed) == 16
        for i, v, epoch in packed:
            totals[by_task[i], int(v != 0)] += 1
    assert (totals == [3600, 10800]).all()
    print("Matched 4x16 vs 8x8 at all 662400 positions and five resume points")


def smoke(root, reference, manifest):
    import noext
    assert "cv2" not in sys.modules
    import train_ddp as tr
    from training.stream import CleanStream

    args, cfg, hp = preset(root)
    out = root / "training" / args.run_name
    out.mkdir(parents=True)
    assert args.resume is None and args.gate_pos_weight == 2.0
    noext.check_inputs(args, cfg["paths"], hp, out, 8)
    case = unittest.TestCase()
    with case.assertRaises(ValueError):
        noext.check_inputs(args, dict(cfg["paths"], external_bg_dir=root), hp, out, 8)
    with case.assertRaises(ValueError):
        noext.check_inputs(args, cfg["paths"], hp, out, 4)
    assert tr.learning_rate(518, 10350, hp) == .0003 and tr.learning_rate(10350, 10350, hp) == .000015
    noext.check_batch(REPO / KIT / "data_prepared")
    torch.manual_seed(hp["seed"])
    keys = "mode refiner_channels ff_widths model_width num_blocks refiner_layers shallow_gate shallow_dim spatial_gate dual_shallow"
    head = tr.MultiTaskHead(**{k: hp[k] for k in keys.split()})
    initial = tr.state_digest(head)
    assert initial == noext.INITIAL and sum(p.numel() for p in head.parameters()) == 9929700
    contract = {k: v for k, v in hp.items() if k != "checkpoint_every"}
    contract.update(steps=10350, external_textures_sha256=None)
    if reference:
        noext.BASE.parent.mkdir(parents=True)
        noext.BASE.symlink_to(reference.resolve())
        target = noext.expected()
        for k in ("manifest_sha256", "frozen_assets_sha256", "tasks"):
            contract[k] = target[k]
        noext.check_contract(contract, initial, 0)
        with case.assertRaises(ValueError):
            noext.check_contract(dict(contract, external_textures_sha256="unwanted"), initial, 0)
    if manifest:
        data = cfg["paths"]["prepared_dir"]
        data.mkdir()
        (data / "manifest.jsonl").symlink_to(manifest.resolve())
        noext.check_manifest(data, contract)
        pools = CleanStream(data, aug_profile="v3").indices
    else:
        pools = [[i] * (12 * n) for i, n in enumerate([45] * 43 + [44, 43, 40])]
    schedule(pools)

    # One backward pass with synthetic frozen features, then reload raw model, EMA and optimizer.
    ema = copy.deepcopy(head).requires_grad_(False)
    opt = torch.optim.AdamW(head.parameters(), lr=tr.learning_rate(1, 10350, hp))
    q = torch.randn(1, 241, 2560)
    shallow = torch.randn(1, 3, 16, 20, 1024)
    prediction, gate = head(q=q, shallow=shallow, shallow_early=shallow, return_gate_logits=True)
    mask = torch.rand(1, 24, 20).round()
    loss = tr.foreground_loss(prediction, torch.zeros_like(prediction), mask) + .05 * tr.spatial_gate_loss(gate, mask)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
    opt.step()
    for a, b in zip(ema.parameters(), head.parameters(), strict=True):
        a.lerp_(b.detach(), 1 - 2/11)
    assert len(opt.state) == 91 and initial != tr.state_digest(ema) != tr.state_digest(head)
    path = tr.save_checkpoint(out, 1, head, opt, contract, ema, recovery=True)
    assert preset(root)[0].resume == "latest"
    assert json.loads((out / "latest.json").read_text())["file"] == "recovery.pt"
    ck = torch.load(path, map_location="cpu", weights_only=True)
    assert ck["config"] == contract
    restored = noext.load_head("MT-M1+", "cpu", path)
    assert tr.state_digest(restored) == tr.state_digest(ema)
    restored.load_state_dict(ck["raw_model"])
    assert tr.state_digest(restored) == tr.state_digest(head)
    restored_opt = torch.optim.AdamW(restored.parameters())
    restored_opt.load_state_dict(ck["optimizer"])
    assert len(restored_opt.state) == 91 and all(int(v["step"]) == 1 for v in restored_opt.state.values())
    assert [tr.v4_save_kind(i, 10350, 3450) for i in (50, 1035, 3450, 6900, 10350)] == [
        "recovery", "recovery", "permanent", "permanent", "permanent"]
    print("NoExt CPU head, losses, AdamW, EMA and recovery passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()
    if args.manifest and not args.reference:
        parser.error("--manifest requires --reference")
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "runs/v3_noext_20261225_8gpu"
        root.mkdir(parents=True)
        prepare(root)
        prepare(root)
        sys.path.insert(0, str(root / "code" / KIT))
        smoke(root, args.reference, args.manifest)
        (root / "train.sh").write_text("different")
        with unittest.TestCase().assertRaises(ValueError):
            prepare(root)
