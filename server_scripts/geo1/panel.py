"""Pin the V3 panel, audit completeness and compare the isolated Geo1 EMA at full horizons."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
import yaml

S = Path(__file__).resolve().parent
BASE = S.parent
KIT = S / "code/vlm_wam_50task_kit"
sys.path.insert(0, str(KIT))
from evaluation.run import PROTOCOL, load_language, result_folder, task_list, write_json
from evaluation.v4 import paired, read
from evaluation.v6b import FASTWAM_SHA256, PANEL_SHA256, STATS_SHA256, V3_SHA256, outcome, schedule
from kit_config import load_config
from policy.inference import file_sha256
from training.features import digest_object
from geometry import gpu_count

FINAL = "checkpoints/step_010350.pt"
OLD = BASE / "training/mt_m1_50t_v3" / FINAL
NEW = S / "training/mt_m1_50t_v3_geo1" / FINAL
# Sorted task names, then the archived accepted list in its original order.
V3_BITS = {8: "909bac74aff7ea629e911382809940ba14ae2725a6b4f0c0c1b8a5033251c800",
           20: "3cd2a5af89ece67e91bab1c07ec4be58e4b5b4f95525ada7bf5c59fb1cfefd45"}


def locked(path, value, create):
    if create and not path.exists():
        write_json(path, value)
    if read(path) != value:
        raise ValueError(f"Unexpected or modified evaluation input: {path}")


def setup(cfg, create):
    paths = cfg["paths"]
    if (paths["output_dir"] != S or Path(os.environ["WORK_DIR"]).resolve() / "runs" != BASE
            or Path(os.environ["VLM_WAM_FIXED_PANEL_DIR"]).resolve() != S / "random_panel"
            or os.environ["VLM_WAM_STEP_LIMIT_SCALE"] != "1.0"):
        raise ValueError("Expected isolated geometry output, fixed panel and full step limits")
    if create:
        for p, sha in [(paths["fastwam_checkpoint"], FASTWAM_SHA256),
                       (paths["dataset_stats"], STATS_SHA256), (OLD, V3_SHA256)]:
            if file_sha256(p) != sha:
                raise ValueError(f"Unexpected reference asset: {p}")
    root = paths["robotwin_root"]
    description = paths["description_root"] or root / "description"
    tasks = task_list(root, description, ["all"])
    limits = yaml.safe_load((root / "task_config/_eval_step_limit.yml").read_text())
    lang = load_language(description)[1]
    source = BASE / "training/mt_m1_50t_v4/random_panel"
    panels = {t: read(source / f"{t}.json") for t in tasks}
    if len(tasks) != 50 or digest_object(panels) != PANEL_SHA256:
        raise ValueError("Expected the archived V3 50 x 20 panel")
    for t, p in panels.items():
        if p["language"] != lang or p["step_limit"] != int(limits[t]):
            raise ValueError(f"Language or horizon changed for {t}")
        # This existing evaluator flag enables prefix reuse. It does not change the model.
        locked(S / "random_panel" / f"{t}.json", dict(p, v6b_scale=1.0), create)
    slots = int(os.environ["NUM_GPUS"]) * int(os.environ["PROCS_PER_GPU"])
    if int(os.environ["NUM_GPUS"]) != gpu_count(S) or slots != gpu_count(S) * 3:
        raise ValueError("Expected three evaluation workers per GPU")
    for count, remaining in [(8, 8), (20, 12)]:
        groups = schedule(slots, remaining)
        if sorted(t for group in groups for t in group) != tasks or not all(groups):
            raise ValueError("Shards must partition all 50 tasks exactly once")
        locked(S / f"shards_n{count}.json", groups, create)
    return panels


def folder(root, t, panel):
    cfg = {"paths": {"output_dir": root}}
    return result_folder(cfg, t, "random", 100000, panel["language"]["files_sha256"])


def complete(root, sha, panels, count, *, resume=False):
    """Check file presence before reading any episode. A stale summary would mask a missing seed."""
    missing = []
    for t, p in panels.items():
        dest = folder(root, t, p) / f"MT-M1+_{sha[:16]}"
        files = [dest / f"{r['seed']}.json" for r in p["accepted"][:count]]
        absent = [f for f in files if not f.is_file() or not f.stat().st_size]
        missing.extend(absent)
        if absent and resume:
            if root != S:
                raise ValueError("Only candidate output may be repaired")
            # Preserve stale candidate caches under a different name, never modify historical runs.
            summaries = [dest / f"summary_{n}.json" for n in (8, 20) if set(absent) & set(files[:n])]
            for f in absent + summaries:
                if f.is_file():
                    backup = f.with_name(f"{f.name}.stale.{time.time_ns()}")
                    f.rename(backup)
                    print(f"[geo1] Preserved stale cache at {backup}")
    if missing:
        print(f"[geo1] Missing {len(missing)}/{50*count} files, first {missing[0]}", flush=True)
        return False
    return True


def outcomes(root, sha, panels, count):
    if not complete(root, sha, panels, count):
        raise SystemExit("No paired report emitted for an incomplete panel")
    values = {}
    for t, p in panels.items():
        dest = folder(root, t, p)
        limit = p["step_limit"]
        values[t] = [outcome(dest, sha, t, row, limit, limit) for row in p["accepted"][:count]]
    return values


def baseline(panels):
    data = outcomes(BASE, V3_SHA256, panels, 20)
    for n, expected in V3_BITS.items():
        bits = "".join(str(int(v)) for t in sorted(data) for v in data[t][:n])
        if hashlib.sha256(bits.encode()).hexdigest() != expected:
            raise ValueError(f"Original V3 outcomes changed at 50 x {n}")
        print(f"[geo1] Verified original V3 {bits.count('1')}/{len(bits)} at 50 x {n}")
    return data


def metrics(groups):
    rows = [x for group in groups for x in group]
    stats = paired(rows, "geo1")
    net = [sum(int(b) - int(a) for a, b in group) for group in groups]
    n = len(rows)
    stats.update(v3_rate=stats["v3_success"]/n, geo1_rate=stats["geo1_success"]/n,
                 delta_percentage_points=100*stats["net"]/n,
                 tasks_improved=sum(d > 0 for d in net), tasks_declined=sum(d < 0 for d in net),
                 tasks_tied=net.count(0))
    rng = np.random.default_rng(20261223)
    sampled = rng.choice(net, (10000, len(groups)), replace=True).sum(1)
    stats["task_bootstrap_delta_pp_95"] = np.percentile(100*sampled/n, [2.5, 97.5]).tolist()
    return stats


def compare(panels, count, sha, reference):
    actual = outcomes(S, sha, panels, count)
    trained = set(torch.load(NEW, weights_only=True, map_location="cpu", mmap=True)["config"]["tasks"])
    if len(trained) != 46 or not trained.issubset(panels):
        raise ValueError("Expected 46 training tasks and four unseen tasks")
    pairs, tasks = {}, {}
    for t, panel in panels.items():
        rows = panel["accepted"][:count]
        pairs[t] = list(zip(reference[t][:count], actual[t], strict=True))
        gained, lost = [], []
        for row, (a, b) in zip(rows, pairs[t], strict=True):
            if a != b:
                (gained if b else lost).append(row["seed"])
        tasks[t] = dict(**paired(pairs[t], "geo1"), gained_seeds=gained, lost_seeds=lost,
                        split="seen" if t in trained else "unseen")
    splits = {k: metrics([pairs[t] for t in tasks if tasks[t]["split"] == k]) for k in ("seen", "unseen")}
    stats = metrics(list(pairs.values()))
    report = dict(protocol=PROTOCOL, domain="random", step_limit_scale=1.0, episodes_per_task=count,
                  preview=count == 8, panel_sha256=PANEL_SHA256, v3_sha256=V3_SHA256, geo1_sha256=sha,
                  overall=stats, splits=splits, tasks=tasks)
    target = S / ("v3_vs_geo1_preview_8.json" if count == 8 else "v3_vs_geo1.json")
    locked(target, report, True)
    print(f"[geo1] Verified 50 x {count}, paired report at {target}")
    print(json.dumps(stats, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "ready", "compare"])
    parser.add_argument("--count", type=int, choices=[8, 20], default=20)
    args = parser.parse_args()
    panels = setup(load_config(), args.mode == "prepare")
    if args.mode == "prepare":
        baseline(panels)
        return
    sha = file_sha256(NEW)
    if args.mode == "ready":
        if not complete(S, sha, panels, args.count, resume=True):
            raise SystemExit(3)
        return
    compare(panels, args.count, sha, baseline(panels))


if __name__ == "__main__":
    main()
