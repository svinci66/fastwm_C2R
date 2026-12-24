"""Validate the original V3 inputs, the D1 material bank and final single-head EMA."""
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import sys

import torch

S = Path(__file__).resolve().parent
sys.path.insert(0, str(S / "code/vlm_wam_50task_kit"))
import d1_recipe as d1
from kit_config import load_config
from policy.inference import load_head
from training.features import digest_object, file_digest

OUT = S / "training" / d1.NAME
BANK = S / "bank.npz"
QA = S / "qa.json"


def record(path, data):
    if path.exists():
        if json.loads(path.read_text()) != data:
            raise ValueError("Changed D1 artifact: " + str(path))
        return
    staging = path.with_suffix(".tmp")
    staging.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    staging.replace(path)


def manifest(root, base):
    path = root / "manifest.jsonl"
    if file_digest(path) != base["manifest_sha256"]:
        raise ValueError("Expected V3 A Clean manifest")
    grouped = defaultdict(list)
    episodes = defaultdict(Counter)
    seeds = defaultdict(set)
    hashes = defaultdict(set)
    files = set()
    with path.open() as stream:
        for row in map(json.loads, stream):
            task, split = row["task"], row["split"]
            if split not in ("train", "holdout") or row["file"] in files:
                raise ValueError("Unexpected or duplicate Clean frame")
            files.add(row["file"])
            hashes[split].add(row["file_sha256"])
            episodes[split][task, row["episode"]] += 1
            seeds[split].add((task, row["seed"]))
            if split == "train":
                grouped[task].append(row)
    if (len(grouped) != 46 or sorted(grouped) != base["tasks"]
            or episodes["train"].keys() & episodes["holdout"].keys()
            or hashes["train"] & hashes["holdout"] or seeds["train"] & seeds["holdout"]):
        raise ValueError("Wrong tasks or overlapping splits")
    for split, count in [("train", 2062), ("holdout", 230)]:
        if len(episodes[split]) != count or set(episodes[split].values()) != {12}:
            raise ValueError("Unexpected Clean trajectory lengths or counts for " + split)
        print(f"[d1] {split}: {count} trajectories, {count * 12} frames")
    return grouped


def pre(paths, base, cpu):
    # CPU notebooks need no OpenGL or OpenCV. Only the bootstrapped GPU job imports the renderer.
    root = paths["prepared_dir"]
    background = Path(os.environ["EXTERNAL_BG_DIR"])
    if root != S.parent / "prepared" or paths["output_dir"] != S or not background.is_dir():
        raise ValueError("Incorrect data, output or texture path")
    if file_digest(paths["vae_path"]) != base["frozen_assets_sha256"]["vae"]:
        raise ValueError("Wrong Wan VAE")
    grouped = manifest(root, base)
    if cpu:
        for task, rows in grouped.items():
            for row in sorted(rows, key=lambda r: r["file_sha256"])[:12]:
                if file_digest(root / row["file"]) != row["file_sha256"]:
                    raise ValueError("Mismatched Clean frame in " + task)
        head = load_head("MT-M1+", "cpu", S.parent / "training/mt_m1_50t_v3/checkpoints/step_010350.pt")
        if sum(p.numel() for p in head.parameters()) != 9929700:
            raise ValueError("Unexpected V3 architecture")
        print("[d1] verified A, Wan VAE, manifest, split isolation and 552 training files")
        return
    if torch.cuda.device_count() != 8:
        raise ValueError("Expected eight GPUs in one container")
    if QA.exists():
        report = json.loads(QA.read_text())
        if report["recipe"] != d1.recipe(S) or report["quality"]["overall"]["coverage"] < .95:
            raise ValueError("D1 sources changed or quality check failed")
        print("[d1] reusing verified materials", report["quality"]["overall"])
        return
    if (OUT / "latest.json").exists() or (OUT / "checkpoints").exists():
        raise ValueError("Existing D1 run has no original QA record. Check the shared directory.")
    from data_tools.frames import texture_files
    from d1_augment import build_bank
    from quality import check
    textures = {p.relative_to(background).as_posix(): file_digest(p) for p in texture_files(background)}
    if digest_object(textures) != base["external_textures_sha256"]:
        raise ValueError("V3 A external background library changed")
    metadata = build_bank(root, BANK)
    print("[d1] Clean training donors", metadata["counts"], "reserved", metadata["reserved"])
    quality = check(root, background, BANK, S)
    record(QA, dict(recipe=d1.recipe(S), bank=metadata, quality=quality))
    print("[d1] QA PASSED", quality["overall"])


def post(base):
    expected = dict(base, d1=d1.recipe(S))
    previous = torch.zeros(46, 5, dtype=torch.int64)
    for step in (3450, 6900, 10350):
        path = OUT / f"checkpoints/step_{step:06d}.pt"
        ck = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
        if ck["step"] != step or ck["config"] != expected:
            raise ValueError(f"Checkpoint config mismatch at step {step}")
        if not all(torch.isfinite(t).all() for k in ("model", "raw_model") for t in ck[k].values()):
            raise ValueError("Nonfinite model or EMA weights")
        opt = ck["optimizer"]["state"]
        if len(opt) != 91 or any(int(t["step"]) != step for t in opt.values()):
            raise ValueError("Optimizer is incomplete")
        totals = d1.validate_counts(ck["d1_counts"], step)
        if (totals < previous).any():
            raise ValueError("Non-monotone D1 placement counts")
        previous = totals
    head = load_head("MT-M1+", "cpu", path)
    if sum(t.numel() for t in head.parameters()) != 9929700:
        raise ValueError("Changed V3 architecture")
    by_task = {t: dict(zip(d1.COLUMNS, row)) for t, row in zip(base["tasks"], totals.tolist())}
    overall = dict(zip(d1.COLUMNS, totals.sum(0).tolist()))
    result = dict(step=step, sha256=file_digest(path), recipe=expected["d1"],
                  placements=overall, tasks=by_task, coverage=1 - overall["fallback"] / 165600)
    record(S / "verified.json", result)
    print("[d1] verified final EMA", result["sha256"], overall, "D1 coverage", result["coverage"])


def main():
    base = d1.reference(S)
    if sys.argv[1:] in (["cpu"], ["pre"]):
        pre(load_config()["paths"], base, cpu=sys.argv[1] == "cpu")
    elif sys.argv[1:] == ["post"]:
        post(base)
    else:
        raise SystemExit("verify.py cpu|pre|post")


if __name__ == "__main__":
    main()
