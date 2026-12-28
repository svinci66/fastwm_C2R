"""Preflight, schedule and audit V3-only or paired full-horizon Clean rollouts."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import torch
import yaml

from paired import (CONTROL, HERE, KIT, START, clean_config, collect, digest_object, load_config,
                    panel_for, read, run, write_json)
from report import FULL, OFFICIAL_CSV, UNSEEN, V3_FULL, official_clean, write_report, write_v3_report
from evaluation.v6b import FASTWAM_SHA256, STATS_SHA256, V3_SHA256
from policy.inference import file_sha256, load_head
from training.features import asset_digests


def prepare(out, ckpt, *, v3_only=False):
    """Validate the live assets without reading or writing another container's plan."""
    cfg = load_config()
    paths = cfg["paths"]
    root, desc = paths["robotwin_root"], paths["description_root"]
    if paths["output_dir"] != out or desc != KIT / "evaluation/official_language":
        raise ValueError("Expected isolated output and the pinned official language package")
    for py in cfg["runtime"].values():
        if not os.access(py, os.X_OK):
            raise ValueError(f"Missing interpreter {py}")
    tasks = run.task_list(root, desc, ["all"])
    limits = yaml.safe_load((root / "task_config/_eval_step_limit.yml").read_text())
    language = run.load_language(desc)[1]
    if len(tasks) != 50 or not language["commit"]:
        raise ValueError("Expected the original 50 RoboTwin tasks and official instructions")
    clean_config(root, tasks[0])
    for path, expected in ((ckpt, V3_SHA256), (paths["dataset_stats"], STATS_SHA256),
                           (paths["fastwam_checkpoint"], FASTWAM_SHA256)):
        print(f"[clean] Verifying {path}", flush=True)
        if file_sha256(path) != expected:
            raise ValueError(f"Unexpected weights or statistics {path}")
    payload = torch.load(ckpt, weights_only=True, map_location="cpu", mmap=True)
    config = payload["config"]
    if payload["step"] != 10350 or sorted(config["tasks"]) != sorted(set(tasks) - UNSEEN):
        raise ValueError("Unexpected V3 A step or alignment tasks")
    head = load_head("MT-M1+", "cpu", ckpt)
    if sum(p.numel() for p in head.parameters()) != 9929700:
        raise ValueError("Unexpected V3 A architecture")
    assets = asset_digests(paths, "M1+")
    if assets != config["frozen_assets_sha256"]:
        raise ValueError("Unexpected Qwen or Wan VAE assets")
    sources = [HERE / "paired.py", HERE / "launch.py", HERE / "report.py", HERE.parent / "d1/patch_evaluator.py",
               KIT / "evaluation/run.py", KIT / "kit_config.py", *sorted((KIT / "policy").glob("*.py")),
               paths["fastwam_root"] / "experiments/robotwin/fastwam_policy/deploy_policy.py",
               paths["fastwam_root"] / "src/fastwam/models/wan22/fastwam.py", root / "envs/_base_task.py",
               root / "task_config/demo_clean.yml", *(root / f"envs/{task}.py" for task in tasks)]
    if v3_only:
        if set(official_clean()) != set(tasks):
            raise ValueError("Historical Clean reference does not cover these tasks")
        sources.append(OFFICIAL_CSV)
    plan = dict(domain="demo_clean", instruction_type="unseen", language=language, start_seed=START,
                limits=limits, counts=[8, 20], control=CONTROL, v3_only=v3_only,
                order="v3 only" if v3_only else "native first on even episode indices",
                checkpoint=str(ckpt), fastwam_sha256=FASTWAM_SHA256, stats_sha256=STATS_SHA256,
                v3_sha256=V3_SHA256, assets=assets, alignment_tasks=config["tasks"],
                sources={str(p): file_sha256(p) for p in sources})
    mode = "V3 A EMA 10350 only" if v3_only else "FastWAM 136320 vs V3 A EMA 10350"
    print(f"[clean] Plan {digest_object(plan)}. {mode}, full limits.")
    return plan


def save_plan(out, plan):
    """Called under the GPU job lock. Never overwrite an incompatible run."""
    filename = out / "plan.json"
    has_progress = any((out / name).exists() for name in ("panel", "pairs", "episodes"))
    if filename.exists():
        try:
            previous = read(filename)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            if has_progress:
                raise ValueError(f"Unreadable plan with existing results. Preserved {filename}") from exc
            backup = filename.with_suffix(f".invalid.{time.time_ns()}")
            filename.rename(backup)
            print(f"[clean] Preserved invalid plan without results in {backup}")
        else:
            if previous != plan:
                raise ValueError(f"Changed inputs or implementation. Keeping original plan {filename}")
            return
    elif has_progress:
        raise ValueError("Existing results lack their original plan")
    write_json(filename, plan)
    if read(filename) != plan:
        raise ValueError(f"Plan verification failed: {filename}")


def audit(out, plan, count):
    rows, pending = [], []
    plan_id = digest_object(plan)
    for task, limit in sorted(plan["limits"].items()):
        panel = panel_for(out, task, plan_id)
        valid, _ = collect(out, panel, count, limit, repair=True, v3_only=plan["v3_only"])
        rows.extend(valid)
        if len(valid) < count:
            pending.append(task)
    return rows, pending


def devices():
    ids = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7").split(",")[:8]
    if len(set(ids)) != 8 or "" in ids or torch.cuda.device_count() < 8:
        raise RuntimeError("Select one server with 8 visible GPUs")
    print("[clean] GPU allocation", [(d, torch.cuda.get_device_name(i)) for i, d in enumerate(ids)])
    return ids


def evaluate(out, tasks, count, ids, attempt, plan):
    # Historical durations affect scheduling only. No scores or Random starts are loaded.
    costs = read(KIT / "evaluation/random_task_seconds.json")
    queue = deque(sorted(tasks, key=lambda t: -costs[t]))
    worker_input = json.dumps(plan, allow_nan=False).encode()
    logs = out / "logs" / f"n{count}_try{attempt}_{time.time_ns()}"
    logs.mkdir(parents=True)
    print(f"[clean] Logs {logs}. Long tasks first, up to 3 workers/GPU.", flush=True)

    def slot(index):
        time.sleep(15 * (index // len(ids)))
        gpu = ids[index % len(ids)]
        while True:
            try:
                task = queue.popleft()
            except IndexError:
                return
            log = logs / f"{task}.log"
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
            command = [sys.executable, "-B", "-u", str(HERE / "paired.py"), str(out), task, str(count)]
            print(f"[clean] START gpu={gpu} task={task} n={count}", flush=True)
            with log.open("w") as stream:
                rc = subprocess.run(command, env=env, input=worker_input, stdout=stream,
                                    stderr=subprocess.STDOUT, pass_fds=(9,)).returncode
            if rc:
                print(f"[clean] ERROR {task} exit={rc} log={log}\n{log.read_text(errors='replace')[-1600:]}", flush=True)
            else:
                print(f"[clean] DONE gpu={gpu} task={task} n={count}", flush=True)

    slots = min(len(queue), 3 * len(ids))
    with ThreadPoolExecutor(max_workers=slots) as pool:
        list(pool.map(slot, range(slots)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--v3-only", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    work = Path(os.environ["WORK_DIR"])
    out = work / "runs" / ("clean_v3_only_20261228_8gpu" if args.v3_only else "clean_native_vs_v3_20261228_8gpu")
    ckpt = work / "runs/training/mt_m1_50t_v3/checkpoints/step_010350.pt"
    plan = prepare(out, ckpt, v3_only=args.v3_only)
    if args.preflight:
        print("[clean] CPU PREFLIGHT PASSED. No plan written or rollouts started.")
        return
    ids = devices()
    save_plan(out, plan)
    unit = "episodes" if args.v3_only else "pairs"
    report = write_v3_report if args.v3_only else write_report
    for count in plan["counts"]:
        for attempt in range(1, 4):
            rows, tasks = audit(out, plan, count)
            print(f"[clean] n={count} verified={len(rows)}/{50 * count} {unit}, pending={len(tasks)} tasks")
            if not tasks:
                break
            if attempt == 3:
                raise RuntimeError(f"Unfinished tasks {tasks}. Inspect logs and rerun to resume the same seeds.")
            evaluate(out, tasks, count, ids, attempt, plan)
        report(out, rows, count)
    print(f"[clean] COMPLETE {out}/{V3_FULL if args.v3_only else FULL}.json")


if __name__ == "__main__":
    main()
