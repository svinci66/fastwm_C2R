"""V3-NoExt invariants for the staged training process and CPU/GPU checks."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import torch

from kit_config import load_config
from policy.inference import load_head
from policy.v4 import V3_SHA256
from training.features import asset_digests, file_digest

S = Path(__file__).resolve().parents[2]
OUT = S / "training/mt_m1_50t_v3_noext"
BASE = S.parent / "training/mt_m1_50t_v3/checkpoints/step_010350.pt"
INITIAL = "5f9870c65cc3aee7283040a2e71d913580c80af8f2df52ddf8f941a9195df9ef"


def expected():
    if file_digest(BASE) != V3_SHA256:
        raise ValueError("Expected the original V3 A step 10350 reference")
    config = torch.load(BASE, weights_only=True, map_location="cpu", mmap=True)["config"]
    if not config["external_textures_sha256"]:
        raise ValueError("Expected V3 A trained with external images")
    return dict(config, external_textures_sha256=None)


def check_paths(paths):
    if paths["external_bg_dir"] is not None or paths["feature_cache_dir"] is not None:
        raise ValueError("NoExt requires external backgrounds and disk feature cache disabled")
    if paths["output_dir"] != S or paths["prepared_dir"] != S.parent / "prepared":
        raise ValueError("Incorrect output or Clean source directory")


def check_inputs(args, paths, hp, out, world):
    # Called in every rank before constructing CleanStream or looking up any texture.
    check_paths(paths)
    if (args.external_bg_dir is not None or args.feature_cache_dir is not None
            or args.init_head or args.v4_parent or args.v6b or args.steps is not None
            or args.stop_after_step is not None or args.resume not in (None, "latest")
            or hp["checkpoint_every"] != 3450 or world != 8 or out != OUT):
        raise ValueError("Use the registered eight-GPU NoExt recipe")


def check_contract(contract, head_sha, rank):
    if head_sha != INITIAL:
        raise ValueError("Expected seed 17 initialization of the original V3 head")
    if rank == 0:
        target = expected()
        if contract != target:
            changed = set(contract) ^ set(target)
            changed.update(k for k in contract.keys() & target.keys() if contract[k] != target[k])
            raise ValueError(f"Unexpected changes relative to V3 A: {sorted(changed)}")
        print("[noext] V3 A recipe and initialization matched. external_textures_sha256=None", flush=True)


def check_manifest(root, target):
    path = root / "manifest.jsonl"
    if file_digest(path) != target["manifest_sha256"]:
        raise ValueError("Expected V3 A's exact Clean manifest")
    grouped = defaultdict(list)
    episodes = defaultdict(Counter)
    seeds = defaultdict(set)
    hashes = defaultdict(set)
    with path.open() as stream:
        for row in map(json.loads, stream):
            split, task = row["split"], row["task"]
            episodes[split][task, row["episode"]] += 1
            seeds[split].add((task, row["seed"]))
            hashes[split].add(row["file_sha256"])
            if split == "train":
                grouped[task].append(row)
    if (sorted(grouped) != target["tasks"] or set(episodes) != {"train", "holdout"}
            or episodes["train"].keys() & episodes["holdout"].keys()
            or seeds["train"] & seeds["holdout"] or hashes["train"] & hashes["holdout"]):
        raise ValueError("Unexpected Clean tasks or overlapping splits")
    for split, count in [("train", 2062), ("holdout", 230)]:
        if len(episodes[split]) != count or set(episodes[split].values()) != {12}:
            raise ValueError("Incorrect trajectory counts for " + split)
    print("[noext] V3 A Clean split verified, 46 tasks, 2062 train trajectories, 24744 train frames")
    return grouped


def check_batch(root):
    # Run only in a bootstrapped GPU container. CPU preflight needs no OpenCV or libGL.
    import numpy as np
    from unittest.mock import patch
    from data_tools import frames
    from training.stream import BalancedBatches, CleanStream

    stream = CleanStream(root, background=None, aug_profile="v3")
    schedule = BalancedBatches(stream.indices, 64, 0, 1, 17, 0, 1, dynamic_aug=True)
    counts = Counter()
    with patch.object(frames, "texture_files", side_effect=AssertionError("External image lookup")), \
            patch.object(frames, "_load_texture", side_effect=AssertionError("External image load")):
        for key in next(iter(schedule)):
            sample = stream[key]
            identity = sample["variant"] == 0
            if np.array_equal(sample["clean"], sample["views"]) != identity:
                raise ValueError(f"Unexpected identity or augmentation at {key}")
            counts[identity] += 1
    if counts != {True: 16, False: 48}:
        raise ValueError("Expected 16 identities and 48 procedural augmentations")
    print("[noext] QA PASSED. 16 Clean + 48 V3 procedural, external image lookups=0")


def preflight(cpu):
    paths = load_config()["paths"]
    check_paths(paths)
    target = expected()
    root = paths["prepared_dir"]
    grouped = check_manifest(root, target)
    if cpu:
        if asset_digests(paths, "M1+") != target["frozen_assets_sha256"]:
            raise ValueError("Unexpected Wan VAE or Qwen weights")
        for rows in grouped.values():
            for row in sorted(rows, key=lambda r: r["file_sha256"])[:12]:
                if file_digest(root / row["file"]) != row["file_sha256"]:
                    raise ValueError("Corrupt Clean frame " + row["file"])
        print("[noext] Verified A, Qwen, Wan VAE and 552 training files. external_bg_dir=None")
    else:
        if torch.cuda.device_count() != 8:
            raise ValueError("Expected eight GPUs")
        print(f"[noext] {torch.cuda.get_device_name(0)}, torch={torch.__version__}, CUDA={torch.version.cuda}")
        check_batch(root)


def post():
    target = expected()
    for step in (3450, 6900, 10350):
        path = OUT / f"checkpoints/step_{step:06d}.pt"
        ck = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
        if ck["step"] != step or ck["config"] != target:
            raise ValueError(f"Checkpoint differs from V3-NoExt at {step}")
        if not all(torch.isfinite(t).all() for k in ("model", "raw_model") for t in ck[k].values()):
            raise ValueError("Nonfinite model or EMA")
        states = ck["optimizer"]["state"]
        if len(states) != 91 or any(int(t["step"]) != step for t in states.values()):
            raise ValueError("Incomplete optimizer state")
    head = load_head("MT-M1+", "cpu", path)
    if sum(p.numel() for p in head.parameters()) != 9929700:
        raise ValueError("Unexpected V3 architecture")
    report = dict(step=step, sha256=file_digest(path), reference=V3_SHA256,
                  snapshot_sha256=file_digest(S / "snapshot.json"), config=target)
    record = S / "verified.json"
    if record.exists():
        if json.loads(record.read_text()) != report:
            raise ValueError("Changed NoExt checkpoint or snapshot")
    else:
        temp = record.with_suffix(".tmp")
        temp.write_text(json.dumps(report, indent=2) + "\n")
        temp.replace(record)
    print("[noext] Verified EMA", report["sha256"], "external_textures_sha256=None")


if __name__ == "__main__":
    if sys.argv[1:] in (["cpu"], ["pre"]):
        preflight(cpu=sys.argv[1] == "cpu")
    elif sys.argv[1:] == ["post"]:
        post()
    else:
        raise SystemExit("noext.py cpu|pre|post")
