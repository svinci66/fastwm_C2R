"""Measure candidate C on Clean training data. No model is saved and no simulator is run."""
import argparse
from collections import Counter
from contextlib import contextmanager
import copy
from datetime import timedelta
import gc
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from kit_config import ROOT, load_config
from policy.inference import load_fastwam, load_head
from policy.v5 import V3_SHA256, V5_CONFIG, V5Head, normalized_states
from train_ddp import shard_contract, state_digest, write_json
from training.features import FrozenFeatures, file_digest
from training.stream import BalancedBatches, CleanStream, samples_as_list
from training.v5 import (OFFSET, PLAN_STEPS, SEED, action_index, calibrate, frozen_digest,
                         gradient_row, losses, night_budget, optimizer_for, state_activity, update)
from training.v5_action import ActionSupervisor

GIB = 2 ** 30


def log(message):
    if dist.get_rank() == 0:
        print("[V5] " + message, flush=True)


def gather(item):
    items = [None] * dist.get_world_size()
    dist.all_gather_object(items, item)
    return items


def verify_inputs(cfg, parent, stream, smoke):
    paths = cfg["paths"]
    if file_digest(parent) != V3_SHA256:
        raise ValueError(f"Expected the original V3 step_010350.pt: {parent}")
    payload = torch.load(parent, map_location="cpu", weights_only=True)
    saved = payload["config"]
    if payload["step"] != OFFSET or "raw_model" not in payload or saved["seed"] != SEED:
        raise ValueError("Expected the V3 EMA and its original sampling schedule")
    del payload
    rank = dist.get_rank()
    assets, manifest, background = shard_contract(paths, "M1+", stream.background, rank)
    if assets != saved["frozen_assets_sha256"]:
        raise ValueError(f"VAE/Qwen checksums differ from V3: {assets}")
    if not smoke:
        for name, actual in (("tasks", stream.tasks), ("manifest_sha256", manifest),
                             ("external_textures_sha256", background), ("aug_profile", stream.aug_profile),
                             ("global_batch", 64)):
            if actual != saved[name]:
                raise ValueError(f"V5 needs the V3 Clean training inputs: {name} differs")
    extra = [{}]
    if rank == 0:
        snapshot = json.loads((ROOT / "env/external_sha256.json").read_text())
        for row in snapshot["leaderboard"]["files"] + snapshot["backbones"]["files"]:
            name = row["name"]
            if name == "dataset_stats.json":
                path = paths["dataset_stats"]
            elif name == "step_136320.pt":
                path = paths["fastwam_checkpoint"]
            elif "umt5" in name:
                path = paths["backbone_root"] / name
            else:
                continue
            if file_digest(path) != row["sha256"]:
                raise ValueError(f"FastWAM asset mismatch: {path}")
            extra[0][name] = row["sha256"]
    dist.broadcast_object_list(extra, src=0)
    return dict(v3_sha256=V3_SHA256, features=assets, action=extra[0], manifest_sha256=manifest,
                external_textures_sha256=background, tasks=stream.tasks, train_frames=len(stream.rows))


def cache_counts(features, supervisor):
    info = supervisor.context_for.cache_info()
    return Counter(clean_hits=features.counts["cache_hits"], clean_misses=features.counts["vae_clean_forwards"],
                   teacher_hits=supervisor.hits, teacher_misses=supervisor.misses, text_hits=info.hits,
                   text_misses=info.misses, qwen_frames=features.qwen.metrics["forwards"])


def action_coverage(stream, schedule, picks):
    items = [batch[i] for batch, i in zip(schedule, picks, strict=True)]
    tasks = Counter(stream.rows[item[0]]["task"] for item in items)
    return dict(tasks=dict(tasks), identity=sum(item[1] == 0 for item in items))


@contextmanager
def calibrated_run(args, cfg, device, started, *, extra_local_steps=0):
    """Keep loaded encoders and the measured prefix alive until the caller exits."""
    rank, world = dist.get_rank(), dist.get_world_size()
    smoke = args.local_smoke
    n_cal, warmup, measured = (4, 2, 4) if smoke == "short" else (32, 30, 100)
    if world != (1 if smoke else 4):
        raise ValueError("Use four ranks for the server probe or one for --local-smoke")
    if args.workers < 0:
        raise ValueError("Invalid number of workers")
    batch = world * 16
    total = n_cal + warmup + measured
    log(f"mode={'local_smoke' if smoke else 'phase1'} world={world} global_batch={batch} "
        f"calibration={n_cal} warmup={warmup} measured={measured}. Verifying inputs.")
    stream = CleanStream(cfg["paths"]["prepared_dir"], None if smoke else args.background, aug_profile="v3")
    inputs = verify_inputs(cfg, args.parent, stream, smoke)
    log(f"Verified V3 EMA, Qwen, VAE and FastWAM. Clean tasks={len(stream.tasks)}, frames={len(stream.rows)}")
    torch.manual_seed(SEED)
    head = V5Head(load_head("MT-M1+", "cpu", args.parent), V5_CONFIG["v5_gain_limit"]).train().to(device)
    before, frozen = state_digest(head), frozen_digest(head)
    if len(set(gather(before))) != 1:
        raise RuntimeError("Ranks must have identical initial candidates before calibration")
    trainable = sum(p.numel() for p in head.parameters() if p.requires_grad)
    if trainable != 1198176:
        raise RuntimeError(f"Unexpected trainable parameter count: {trainable}")
    # Calibration uses later Clean slots. Timed updates start at the exact planned V5 prefix.
    calibration = BalancedBatches(stream.indices, batch, rank, world, SEED, OFFSET + PLAN_STEPS,
                                  OFFSET + PLAN_STEPS + n_cal, dynamic_aug=True)
    prefix = BalancedBatches(stream.indices, batch, rank, world, SEED, OFFSET,
                             OFFSET + warmup + measured, dynamic_aug=True)
    schedule = list(calibration) + list(prefix)
    picks = [action_index(step, rank, 16) for run in (calibration, prefix) for step in range(run.start, run.end)]
    coverage = dict(calibration=action_coverage(stream, schedule[:n_cal], picks[:n_cal]),
                    updates=action_coverage(stream, schedule[n_cal:], picks[n_cal:]))
    loader = DataLoader(stream, batch_sampler=schedule, collate_fn=samples_as_list, num_workers=args.workers,
                        multiprocessing_context="spawn" if args.workers else None)
    log("Loading frozen FastWAM, shared VAE and text encoder")
    # Outside inference_mode: backward needs to save frozen tensors for the student.
    policy = load_fastwam(cfg["paths"], device)
    supervisor = ActionSupervisor(policy)
    if smoke:
        # On a 32 GiB workstation free T5 before starting the Qwen process.
        for items, pick in zip(schedule, picks, strict=True):
            supervisor.context_for(stream.rows[items[pick][0]]["instruction"])
        for slot, group in enumerate(BalancedBatches(stream.indices, batch, rank, world, SEED,
                                                  OFFSET, OFFSET + extra_local_steps, True), OFFSET):
            index = action_index(slot, rank, 16)
            supervisor.context_for(stream.rows[group[index][0]]["instruction"])
        policy.model.text_encoder = None
        gc.collect()
        torch.cuda.empty_cache()
    load_peak = torch.cuda.max_memory_allocated(device)
    log("Loading Qwen in a separate process, single-sample inference as in V4")
    with FrozenFeatures(cfg["paths"], cfg["runtime"]["qwen_python"], "M1+", device, inputs["features"],
                        None, dual_shallow=True, vae=policy.model.vae) as features:
        batches = iter(loader)
        dist.barrier()
        torch.cuda.synchronize(device)
        init_seconds = time.perf_counter() - started
        log(f"Ready after {init_seconds:.1f}s. Checking V3 identity and native FastWAM parity")
        cal_start = time.perf_counter()
        rows = []
        for i in range(n_cal):
            samples = next(batches)
            visual, action, parity = losses(head, features, supervisor, samples, picks[i], check=i == 0)
            if i == 0:
                initial_parity = parity
            row = gradient_row(head, visual, action)
            rows.append(row)
            if i == 0 or (i + 1) % 8 == 0 or i + 1 == n_cal:
                log(f"calibration {i+1}/{n_cal} visual_grad={row['visual_grad']:.6g} "
                    f"action_grad={row['action_grad']:.6g} cosine={row['cosine']}")
        calibration_stats = calibrate(rows)
        weight = calibration_stats["action_weight"]
        if state_digest(head) != before or any(p.grad is not None for p in head.parameters()):
            raise RuntimeError("Calibration modified the initial candidate or accumulated gradients")
        cal_seconds = time.perf_counter() - cal_start
        log(f"calibrated lambda={weight:.7g}, negative cosine batches={calibration_stats['negative_cosines']}/{n_cal}")
        ema = copy.deepcopy(head).eval().requires_grad_(False)
        ddp = DistributedDataParallel(head, device_ids=[device.index])
        optimizer = optimizer_for(head)
        train_rows, identity, peak_used = [], 0, 0
        dist.barrier()
        torch.cuda.synchronize(device)
        warmup_start = time.perf_counter()
        for step in range(1, warmup + measured + 1):
            if step == warmup + 1:
                dist.barrier()
                torch.cuda.synchronize(device)
                warmup_seconds = time.perf_counter() - warmup_start
                before_counts = cache_counts(features, supervisor)
                prior_peak = torch.cuda.max_memory_allocated(device)
                torch.cuda.reset_peak_memory_stats(device)
                timed_start = time.perf_counter()
            step_start = time.perf_counter()
            samples = next(batches)
            identity += sum(s["variant"] == 0 for s in samples)
            optimizer.zero_grad(set_to_none=True)
            visual, action, _ = losses(ddp, features, supervisor, samples, picks[n_cal + step - 1])
            metrics = update(head, ema, optimizer, step, visual, action, weight)
            if step == warmup:
                warmup_states = normalized_states(policy, [s["state"] for s in samples])
                warmup_activity = {k: state_activity(module, warmup_states)
                                   for k, module in (("raw", head), ("ema", ema))}
            torch.cuda.synchronize(device)
            free, capacity = torch.cuda.mem_get_info(device)
            peak_used = max(peak_used, capacity - free)
            elapsed = time.perf_counter() - step_start
            train_rows.append(dict(step=step, elapsed=elapsed, **metrics))
            phase = "warmup" if step <= warmup else "timed"
            index, count = (step, warmup) if step <= warmup else (step - warmup, measured)
            if index == 1 or index % 10 == 0 or index == count:
                log(f"{phase} {index}/{count} visual={metrics['visual']:.6f} action={metrics['action']:.6f} "
                    f"grad={metrics['grad_norm']:.5g} step_s={elapsed:.3f} sampled_gpu_GiB={peak_used/GIB:.2f}")
        dist.barrier()
        torch.cuda.synchronize(device)
        wall = time.perf_counter() - timed_start
        after_counts = cache_counts(features, supervisor)
        if any(p.grad is not None or p.requires_grad for p in policy.model.parameters()):
            raise RuntimeError("Expected frozen FastWAM with no gradients")
        if frozen_digest(head) != frozen or any(not torch.equal(p, ep)
                for p, ep in zip(head.parameters(), ema.parameters(), strict=True) if not p.requires_grad):
            raise RuntimeError("A frozen V3 parameter changed")
        after, ema_after = state_digest(head), state_digest(ema)
        if before in (after, ema_after) or after == ema_after:
            raise RuntimeError("Expected separate raw and EMA updates")
        gain_norm = float(head.gain[-1].weight.detach().norm())
        if not 0 < gain_norm < float("inf"):
            raise RuntimeError("No finite update to the zero-initialized state projection")
        if after_counts["qwen_frames"] != total * 16 or supervisor.hits + supervisor.misses != total:
            raise RuntimeError("Incorrect visual or action sampling count")
        timed_cache = {k: after_counts[k] - before_counts[k] for k in after_counts}
        last_states = normalized_states(policy, [s["state"] for s in samples])
        activity = {k: state_activity(module, last_states) for k, module in (("raw", head), ("ema", ema))}
        result = dict(rank=rank, gpu=torch.cuda.get_device_name(device), torch=str(torch.__version__),
                      action_coverage=coverage,
                      init_s=init_seconds, calibration_s=cal_seconds, warmup_s=warmup_seconds, measured_s=wall,
                      state_activity=activity, warmup_activity=warmup_activity,
                      timed_step_s=[r["elapsed"] for r in train_rows[warmup:]], cache=timed_cache,
                      initial_parity_max_abs=initial_parity, identity=identity, state_projection_norm=gain_norm,
                      before_sha256=before, after_sha256=after, ema_sha256=ema_after, frozen_sha256=frozen,
                      capacity_gib=capacity/GIB, sampled_gpu_peak_gib=peak_used/GIB,
                      trainer_load_peak_gib=load_peak/GIB, trainer_prior_peak_gib=prior_peak/GIB,
                      trainer_timed_peak_gib=torch.cuda.max_memory_allocated(device)/GIB,
                      qwen=features.qwen.metrics)
        del batches, loader
        stats = finish_probe(result, args, started, warmup, measured, calibration_stats, inputs,
                             train_rows, trainable, rows)
        yield SimpleNamespace(ddp=ddp, ema=ema, optimizer=optimizer, stream=stream, features=features,
                              supervisor=supervisor, inputs=inputs, frozen=frozen, stats=stats,
                              start=warmup + measured)


def finish_probe(result, args, started, warmup, measured, calibration_stats, inputs, train_rows, trainable, rows):
    reports = gather(result)
    world = dist.get_world_size()
    batch = world * 16
    smoke = args.local_smoke
    stats = None
    if dist.get_rank() == 0:
        for key in ("before_sha256", "after_sha256", "ema_sha256", "frozen_sha256"):
            if len({r[key] for r in reports}) != 1:
                raise RuntimeError(f"DDP rank divergence: {key}")
        if sum(r["identity"] for r in reports) * 4 != batch * (warmup + measured):
            raise RuntimeError("Unexpected identity fraction")
        stats = summarize(reports, measured, calibration_stats, smoke, args.hours)
        stats["elapsed_s"] = round(time.perf_counter() - started, 2)
        stats.update(trainable_parameters=trainable, warmup_steps=warmup, measured_steps=measured,
                     local_test=smoke,
                     visual_batch=batch, action_batch=world, train_tasks=len(inputs["tasks"]))
        norms = [r["grad_norm"] for r in train_rows]
        stats.update(grad_norm_p50_p95_max=np.percentile(norms, [50, 95, 100]).tolist(),
                     clipped_updates=sum(n > 1.0 for n in norms))
        report = dict(summary=stats, inputs=inputs, ranks=reports, gradient_rows=rows,
                      updates=train_rows, calibration=calibration_stats, seed=SEED, plan_steps=PLAN_STEPS,
                      candidate=V5_CONFIG)
        write_json(args.out / "report.json", report)
        write_json(args.out / "summary.json", stats)
        print(f"[V5] report: {args.out / 'report.json'}", flush=True)
        tag = "V5 LOCAL SMOKE" if smoke else "V5 PHASE1"
        print(f"===== BEGIN {tag} =====\n{json.dumps(stats, indent=2, allow_nan=False)}\n===== END {tag} =====",
              flush=True)
    shared = [stats]
    dist.broadcast_object_list(shared, src=0)
    return shared[0]


def probe(args, cfg, device, started):
    with calibrated_run(args, cfg, device, started):
        pass


def summarize(reports, measured, calibration, smoke, hours):
    slowest = np.max([r["timed_step_s"] for r in reports], axis=0)
    sec = max(r["measured_s"] for r in reports) / measured
    counts = sum((Counter(r["cache"]) for r in reports), Counter())
    hits = {k: round(counts[k + "_hits"] / (counts[k + "_hits"] + counts[k + "_misses"]), 5)
            for k in ("clean", "teacher", "text")}
    activity = {kind: {k: round(float(np.mean([r["state_activity"][kind][k] for r in reports])), 7)
                       for k in reports[0]["state_activity"][kind]} for kind in ("raw", "ema")}
    coverage = {}
    for phase in ("calibration", "updates"):
        draws = [r["action_coverage"][phase] for r in reports]
        by_task = sum((Counter(row["tasks"]) for row in draws), Counter())
        coverage[phase] = dict(tasks=len(by_task), samples=sum(by_task.values()),
                               identity=sum(row["identity"] for row in draws))
    return dict(mode="local_smoke" if smoke else "four_gpu_phase1", status="passed",
                initial_v3_equal=True, native_action_max_abs=max(max(r["initial_parity_max_abs"].values())
                                                                  for r in reports),
                ddp_hashes_match=True if not smoke else None, frozen_gradients=0, calibration=calibration,
                last_batch_bf16_scales=activity, action_coverage=coverage, gpus=[r["gpu"] for r in reports],
                phase_s={k: round(max(r[k] for r in reports), 2)
                         for k in ("init_s", "calibration_s", "warmup_s", "measured_s")},
                seconds_per_step=round(sec, 5), slowest_rank_step_p50_p95=np.percentile(slowest, [50, 95]).tolist(),
                sampled_gpu_peak_gib=[round(r["sampled_gpu_peak_gib"], 2) for r in reports],
                capacity_gib=[round(r["capacity_gib"], 2) for r in reports],
                timed_cache_hit_fraction=hits, night_budget=None if smoke else night_budget(sec, hours))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--background", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--hours", type=float, default=13.0)
    parser.add_argument("--local-smoke", nargs="?", const="short", choices=("short", "extended"),
                        help="Single GPU test with pre-encoded text, no external textures or budget projection")
    args = parser.parse_args()
    if not args.local_smoke and not args.background:
        parser.error("The four-GPU test requires the V3 external textures")
    night_budget(1, args.hours)
    os.environ.update(VLM_WAM_QWEN_BATCH="1", VLM_WAM_MEM_CLEAN_CACHE="1")
    started = time.perf_counter()
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", timeout=timedelta(minutes=45), device_id=device)
    try:
        if dist.get_rank() == 0:
            args.out.mkdir(parents=True, exist_ok=True)
            if (args.out / "report.json").exists() or (args.out / "summary.json").exists():
                raise FileExistsError("Choose an unused diagnostics directory")
        dist.barrier()
        probe(args, load_config(args.config), device, started)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
