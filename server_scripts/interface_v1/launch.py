"""Register both domains, evaluate N and A, then fit and compare L/Rz/Rp."""
import argparse
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import torch

from clean_pair.paired import read, write_json, seal, unseal
from deployment import checkpoint, load_trained
from kit_config import ROOT
from policy.inference import file_sha256
from training.features import digest_object
import panel
import preflight
import report
import timing

HERE = Path(__file__).resolve().parent
NA, RGB = panel.GROUPS
PY = [sys.executable, "-B", "-u"]
TORCHRUN = PY + ["-m", "torch.distributed.run", "--standalone", "--nnodes=1", "--nproc_per_node=8"]


def jobs(plan):
    return [(d, t) for t in plan["tasks"] for d in panel.DOMAINS]


def rows(out, plan, count, arms):
    return [r for d, t in jobs(plan) for r in panel.collect(out, plan, d, t, count, arms)]


def missing_jobs(out, plan, count, arms):
    if not arms:
        return [(d, t) for d, t in jobs(plan)
                if len(panel.panel_for(out, plan, d, t)["accepted"]) < count]
    todo = {(r["domain"], r["task"]) for r in rows(out, plan, count, arms) if r["status"] == "pending"}
    return [k for k in jobs(plan) if k in todo]


@contextmanager
def stage(out, key, cards, plan=None):
    began, completed = time.monotonic(), False
    print(f"[interface] START {key} gpus={cards}", flush=True)
    try:
        yield
        completed = True
    finally:
        record = dict(stage=key, gpus=cards, seconds=time.monotonic() - began, completed=completed,
                      timestamp=time.time())
        with (out / "stages.jsonl").open("a") as f:
            f.write(json.dumps(record) + "\n")
            f.flush()
            os.fsync(f.fileno())
        print("[interface]", record, flush=True)
        if plan is not None:
            report.budget(out, plan)


def run(cmd, *, gpu=None, log=None, timeout=None):
    env = dict(os.environ)
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = gpu
    options = dict(env=env, pass_fds=(9,), timeout=timeout, check=True)
    if log is None:
        return subprocess.run(cmd, **options)
    try:
        with log.open("x") as f:
            subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, **options)
    except subprocess.CalledProcessError:
        print(f"[interface] ERROR {log}\n{log.read_text(errors='replace')[-1800:]}", flush=True)
        raise


def validate_render(out, log=None, *, readonly=False):
    marker = out / "invalid_render.json"
    if marker.exists():
        raise ValueError(f"Invalid renderer. Preserve {out} and use a fresh ID after repair.")
    # A crash can occur after a result was sealed but before the parent saw the exit code.
    for file in [log] if log else (out / "logs").glob("*/*.log"):
        if not file.is_file():
            continue
        with file.open("rb") as stream:
            if any(b"oidn error" in line.lower() for line in stream):
                if not readonly:
                    write_json(marker, dict(log=str(file)))
                raise RuntimeError(f"OIDN rendering failure in {file}. Preserve {out} and use a fresh ID after repair.")


def dispatch(out, plan, todo, count, arms, ids):
    costs = read(ROOT / "evaluation/random_task_seconds.json")
    queue = deque(sorted(todo, key=lambda k: -costs[k[1]]))
    logdir = out / "logs" / f"{''.join(arms) or 'panel'}_{count}_{time.time_ns()}"
    logdir.mkdir(parents=True)
    slots = min(len(todo), len(ids) * plan["workers_per_gpu"])
    print(f"[interface] {len(todo)} task/domain jobs, {slots} slots, logs {logdir}")
    failures = []

    def slot(index):
        gpu = ids[index % len(ids)]
        if index >= len(ids):
            time.sleep(12)
        while not failures:
            try:
                domain, task = queue.popleft()
            except IndexError:
                return
            log = logdir / f"{domain}_{task}.log"
            print(f"[interface] gpu={gpu} {domain}/{task} n={count} arms={arms}", flush=True)
            try:
                try:
                    run(PY + [str(HERE / "worker.py"), str(out), domain, task, str(count), *arms],
                        gpu=gpu, log=log)
                finally:
                    validate_render(out, log)
            except Exception as exc:
                failures.append(exc)
                return

    with ThreadPoolExecutor(max_workers=slots) as pool:
        list(pool.map(slot, range(slots)))
    if failures:
        raise failures[0]


def execute(out, plan, ids, count, arms, key):
    if (out / "invalid_render.json").exists():
        raise ValueError(f"Invalid renderer. Do not reuse {out}")
    pending = missing_jobs(out, plan, count, arms)
    if pending:
        with stage(out, key, len(ids), plan):
            try:
                dispatch(out, plan, pending, count, arms, ids)
            finally:
                if arms and not (out / "invalid_render.json").exists():
                    report.summarize(out, plan, count, arms, rows(out, plan, count, arms))
            if missing_jobs(out, plan, count, arms):
                raise RuntimeError(f"Incomplete {key}, inspect the logs and resume")
    if not arms:
        print("[interface] Locked both domains", panel.lock_panel(out, plan))
        return
    results = rows(out, plan, count, arms)
    if not pending:
        report.summarize(out, plan, count, arms, results)
    for arm in arms:
        print(f"[interface] {key} {arm}", dict(Counter(r["status"] for r in results if r["arm"] == arm)))
    if plan["size"] == 1 and any(r["status"] != "ok" for r in results):
        raise RuntimeError("Both complete N/A smoke pairs required")


def check_gradients(check, inputs, micro=2):
    batch = check["rank_batch"]
    if (check["max_clean_encoding_error"] != 0 or check["row"]["split"] != "holdout"
            or batch["micro"] != micro or batch["samples"] != 8
            or check["shared_init_sha256"] != inputs["shared_init_sha256"]
            or check["frozen_assets_sha256"] != inputs["frozen_assets_sha256"]):
        raise ValueError("Invalid gradient smoke evidence")
    for arm in RGB:
        result = check["arms"][arm]
        rank = batch["arms"][arm]
        if not math.isfinite(rank["rec"] + rank["gate"] + rank["grad_norm"]) or rank["grad_norm"] <= 0:
            raise ValueError(f"Failed accumulated gradient for {arm}")
        fields = ["prediction_grad", "shared_grad"]
        if arm != "L":
            fields.append("decoder_grad")
            if result["decoder_init_sha256"] != inputs["decoder_init_sha256"]:
                raise ValueError("RGB initialization changed")
        if (result["vae_grad_tensors"] or result["qwen_grad_tensors"]
                or result["trainable_parameters"] != (9929700 if arm == "L" else 10028496)
                or not result["resume"]["fixed_gradient_replay"]
                or any(not math.isfinite(result[k]) or result[k] <= 0 for k in fields)):
            raise ValueError(f"Failed reconstruction gradient or restart for {arm}")


def smoke(out, spec, gpu, *, gradients):
    # Separate test records. Never promote a smoke episode into the formal panel.
    root = out / "checks"
    if (root / "invalid_render.json").exists():
        raise ValueError(f"Renderer error in {root}, use a fresh ID after repair")
    test = dict(spec, tasks=["click_bell"], trained=["click_bell"], size=1, workers_per_gpu=1,
                excluded={}, test_only=True)
    preflight.lock(root / "plan.json", test)
    if gradients:
        path = out / "training/smoke.json"
        if not path.exists():
            with stage(root, "gradient_check", 1):
                run(PY + [str(HERE / "train.py"), "smoke", "--reference", spec["checkpoint"],
                          "--micro", str(spec["micro"])], gpu=gpu)
        check_gradients(read(path), read(out / "training_inputs.json"), spec["micro"])
    execute(root, test, [gpu], 1, [], "smoke_panel")
    execute(root, test, [gpu], 1, NA, "smoke_NA")
    if not (root / "regression.json").exists():
        with stage(root, "regression", 1):
            run(PY + [str(HERE / "timing.py"), str(root), "regression"], gpu=gpu)
    regression = unseal(root / "regression.json")
    if regression["plan"] != digest_object(test):
        raise ValueError("Changed regression plan")
    for r in rows(root, test, 1, NA):
        if regression["hashes"][r["domain"]][r["arm"]] != r["first_chunk_sha256"]:
            raise ValueError("Regression does not match closed-loop actions")
    return set().union(*(set(range(panel.START, panel.panel_for(root, test, d, "click_bell")["next_seed"]))
                         for d in panel.DOMAINS))


def register(out, spec, excluded, smoke_seeds):
    file = out / "plan.json"
    if file.exists():
        excluded = read(file)["excluded"]
    else:
        excluded["click_bell"] = sorted(set(excluded.get("click_bell", [])) | smoke_seeds)
    if not smoke_seeds.issubset(excluded["click_bell"]):
        raise ValueError("Development seeds overlap the candidate pool")
    plan = dict(spec, excluded=excluded)
    preflight.lock(file, plan)
    preflight.lock(out / "plan_digest.json", {"sha256": digest_object(plan)})
    return plan


def trained(out, arm):
    path = out / "training" / arm / "summary.json"
    if not path.exists():
        return False
    summary = read(path)
    last = summary["final_checkpoint"]
    config = summary["config"]
    if (last != read(path.parent / "latest.json") or last["step"] != 10350 or summary["arm"] != arm
            or summary["exposures"] != 662400 or last["file"] != "checkpoints/step_010350.pt"
            or file_sha256(checkpoint(out, arm)) != last["sha256"]
            or config["plan_sha256"] != file_sha256(out / "plan.json")
            or config != dict(read(out / "training/contract.json"), arm=arm)
            or summary["ordered_inputs_sha256"] != read(out / "training/L/trace/010350.json")["ordered_inputs_sha256"]):
        raise ValueError(f"Training contract or final EMA changed for {arm}")
    preflight.lock(out / "weights" / f"{arm}.json", dict(sha256=last["sha256"]))
    load_trained(out, arm, "cpu")
    return True


def fit_all(out, plan):
    if not all((out / "training" / arm / "summary.json").exists() for arm in RGB):
        with stage(out, "nccl", 8, plan):
            run(TORCHRUN + [str(HERE.parent / "geo1/check_nccl.py")], timeout=240)
    for arm in RGB:
        if not trained(out, arm):
            with stage(out, arm, 8, plan):
                run(TORCHRUN + [str(HERE / "train.py"), arm, "--reference", plan["checkpoint"],
                                "--micro", str(plan["micro"])])
                if not trained(out, arm):
                    raise RuntimeError(f"No verified final {arm} EMA")


def benchmark(out, plan, gpu, arms):
    # Resume a partial timing suite only on the same physical device.
    tag = "all" if len(arms) == 5 else "NA"
    base = out / "timing" / tag
    for previous in sorted(base.glob("*/complete.json"), reverse=True):
        done = unseal(previous)
        if done["plan"] != digest_object(plan):
            raise ValueError("Timing belongs to a different plan")
        timing.table(out, plan, previous.parent, arms)
        print("[interface] Rechecked timing", previous.parent)
        return
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
    code = "import timing,json; print(json.dumps(timing.device()))"
    hardware = json.loads(subprocess.check_output(PY + ["-c", code], env=env))
    folder = base / digest_object(hardware)[:24]
    folder.mkdir(parents=True, exist_ok=True)
    for arm in arms:
        if not (folder / f"{arm}.json").exists():
            with stage(out, f"time_{arm}", 1, plan):
                run(PY + [str(HERE / "timing.py"), str(out), arm, str(folder)], gpu=gpu)
    table = timing.table(out, plan, folder, arms)
    seal(folder / "complete.json", dict(plan=digest_object(plan), hardware=hardware, results=table))
    print("[interface] Timing table", folder / "timing.csv")


def status(out, *, publish=False):
    print("[interface]", out)
    for folder in (out / "checks", out):
        if (folder / "invalid_render.json").exists():
            raise ValueError(f"Invalid renderer: {folder}")
        if not (folder / "plan.json").exists():
            print(folder.name, "awaiting plan")
            continue
        plan = read(folder / "plan.json")
        if folder == out and read(out / "plan_digest.json")["sha256"] != digest_object(plan):
            raise ValueError("Plan changed")
        n = plan["size"]
        total = sum(len(panel.panel_for(folder, plan, d, t)["accepted"]) for d, t in jobs(plan))
        print(folder.name, "registered", total, "/", n * len(jobs(plan)))
        if not (folder / "panel/lock.json").exists():
            continue
        for group in (panel.GROUPS if n == 20 else [NA]):
            if group == RGB and not all((out / "weights" / f"{arm}.json").exists() for arm in group):
                continue
            for count in ([1] if n == 1 else (8, 20)):
                data = rows(folder, plan, count, group)
                for arm in group:
                    for d in panel.DOMAINS:
                        print(folder.name, count, arm, d, dict(Counter(
                            r["status"] for r in data if r["arm"] == arm and r["domain"] == d)))
                if publish:
                    report.summarize(folder, plan, count, group, data)
        if publish:
            report.budget(folder, plan)
    for arm in RGB:
        dest = out / "training" / arm
        for name in ("progress", "latest"):
            path = dest / (name + ".json")
            if path.exists():
                print(arm, name, read(path))
    for path in sorted((out / "timing").glob("*/*/timing.csv")):
        print("[interface] timing", path)


def devices(smoke_only):
    count = 1 if smoke_only else 8
    ids = os.environ.get("CUDA_VISIBLE_DEVICES", ",".join(map(str, range(count)))).split(",")[:count]
    if "" in ids or len(set(ids)) != count or torch.cuda.device_count() < count:
        raise RuntimeError(f"Need {count} visible CUDA devices in one container")
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(ids)
    return ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    for option in ("preflight", "status", "report", "smoke-only"):
        mode.add_argument("--" + option, action="store_true")
    parser.add_argument("--na-only", action="store_true")
    args = parser.parse_args()
    work = Path(os.environ["WORK_DIR"]).resolve()
    out = Path(os.environ["VLM_WAM_OUTPUT_DIR"]).resolve()
    if out.parent != work / "runs" or not out.name.startswith("interface_v1_"):
        raise ValueError("Unexpected output path")
    for folder in (out, out / "checks"):
        validate_render(folder, readonly=args.status)
    if args.status or args.report:
        return status(out, publish=args.report)
    ref = work / "runs/training/mt_m1_50t_v3/checkpoints/step_010350.pt"
    micro, workers = int(os.getenv("INTERFACE_MICRO", "2")), int(os.getenv("INTERFACE_WORKERS", "2"))
    if micro not in (1, 2, 4, 8) or workers not in (1, 2):
        raise ValueError("Expected microbatch 1/2/4/8 and 1/2 evaluation workers per GPU")
    with stage(out, "preflight", 0):
        spec, excluded = preflight.audit(work, out, ref, training=not args.na_only, micro=micro, workers=workers)
    report.budget(out, spec)
    if args.preflight:
        print("[interface] CPU PREFLIGHT PASSED", "N/A" if args.na_only else "all arms")
        return
    ids = devices(args.smoke_only)
    with stage(out, "smoke", 1, spec):
        used = smoke(out, spec, ids[0], gradients=not args.na_only)
    if args.smoke_only:
        return
    plan = register(out, spec, excluded, used)
    execute(out, plan, ids, 20, [], "panel")
    for count in plan["counts"]:
        execute(out, plan, ids, count, NA, f"NA{count}")
    if not args.na_only:
        fit_all(out, plan)
        for count in plan["counts"]:
            execute(out, plan, ids, count, RGB, f"RGB{count}")
    benchmark(out, plan, ids[0], NA if args.na_only else NA + RGB)
    report.budget(out, plan)
    print("[interface] Finished. See coverage and missing reasons:", out / "reports")


if __name__ == "__main__":
    main()
