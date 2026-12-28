"""Preflight, schedule and audit two cumulative full-horizon Clean panels."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
import time

import torch
import yaml

from paired import (CONTROL, HERE, KIT, START, clean_config, collect, digest_object, load_config,
                    panel_for, read, run)
from report import UNSEEN, write_report
from evaluation.v6b import FASTWAM_SHA256, STATS_SHA256, V3_SHA256
from policy.inference import file_sha256, load_head
from training.features import asset_digests


def prepare(out, ckpt):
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
    plan = dict(domain="demo_clean", instruction_type="unseen", language=language, start_seed=START,
                limits=limits, counts=[8, 20], control=CONTROL, order="native first on even episode indices",
                checkpoint=str(ckpt), fastwam_sha256=FASTWAM_SHA256, stats_sha256=STATS_SHA256,
                v3_sha256=V3_SHA256, assets=assets, alignment_tasks=config["tasks"],
                sources={str(p): file_sha256(p) for p in sources})
    filename = out / "plan.json"
    if filename.exists():
        if read(filename) != plan:
            raise ValueError(f"Changed inputs or implementation. Keeping original plan {filename}")
    else:
        if (out / "pairs").exists() or (out / "panel").exists():
            raise ValueError("Existing results lack their original plan")
        run.write_json(filename, plan)
    print(f"[clean] Plan {digest_object(plan)}. FastWAM 136320 vs V3 A EMA 10350, full limits.")
    return plan


def audit(out, plan, count):
    rows, pending = [], []
    plan_id = digest_object(plan)
    for task, limit in sorted(plan["limits"].items()):
        panel = panel_for(out, task, plan_id)
        valid, _ = collect(out, panel, count, limit, repair=True)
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


def evaluate(out, tasks, count, ids, attempt):
    # Historical durations affect scheduling only. No scores or Random starts are loaded.
    costs = read(KIT / "evaluation/random_task_seconds.json")
    queue = deque(sorted(tasks, key=lambda t: -costs[t]))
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
                rc = subprocess.run(command, env=env, stdout=stream, stderr=subprocess.STDOUT, pass_fds=(9,)).returncode
            if rc:
                print(f"[clean] ERROR {task} exit={rc} log={log}\n{log.read_text(errors='replace')[-1600:]}", flush=True)
            else:
                print(f"[clean] DONE gpu={gpu} task={task} n={count}", flush=True)

    slots = min(len(queue), 3 * len(ids))
    with ThreadPoolExecutor(max_workers=slots) as pool:
        list(pool.map(slot, range(slots)))


def main():
    work = Path(os.environ["WORK_DIR"])
    out = work / "runs/clean_native_vs_v3_20261228_8gpu"
    ckpt = work / "runs/training/mt_m1_50t_v3/checkpoints/step_010350.pt"
    plan = prepare(out, ckpt)
    if sys.argv[1:] == ["--preflight"]:
        print("[clean] CPU PREFLIGHT PASSED. No rollouts started.")
        return
    ids = devices()
    for count in plan["counts"]:
        for attempt in range(1, 4):
            rows, tasks = audit(out, plan, count)
            print(f"[clean] n={count} verified={len(rows)}/{50 * count} pairs, pending={len(tasks)} tasks")
            if not tasks:
                break
            if attempt == 3:
                raise RuntimeError(f"Unfinished tasks {tasks}. Inspect logs and rerun to resume the same seeds.")
            evaluate(out, tasks, count, ids, attempt)
        write_report(out, rows, count)
    print(f"[clean] COMPLETE {out}/native_vs_v3.json")


if __name__ == "__main__":
    main()
