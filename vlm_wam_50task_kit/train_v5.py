"""One allocation for V5 calibration, a timed training prefix and the remaining Clean steps."""
import argparse
from contextlib import contextmanager
import copy
from datetime import timedelta
import os
from pathlib import Path
import time
from types import SimpleNamespace

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from kit_config import load_config
from policy.inference import load_fastwam, load_head
from policy.v5 import V5Head
from probe_v5 import calibrated_run, gather, log, verify_inputs
from train_ddp import save_checkpoint, state_digest, write_json
from training.features import FrozenFeatures
from training.stream import BalancedBatches, CleanStream, samples_as_list
from training.v5 import OFFSET, PLAN_STEPS, SEED, action_index, frozen_digest, losses, optimizer_for, update
from training.v5_action import ActionSupervisor
from training.v5_run import contract, permanent_steps, read_plan, restore, select_steps


def checked_hashes(state):
    head = state.ddp.module
    if frozen_digest(head) != state.frozen or any(
            not torch.equal(p, ep) for p, ep in zip(head.parameters(), state.ema.parameters(), strict=True)
            if not p.requires_grad):
        raise RuntimeError("V3 frozen weights changed")
    if any(p.requires_grad or p.grad is not None for p in state.supervisor.model.parameters()):
        raise RuntimeError("Unexpected FastWAM gradient")
    if not all(torch.isfinite(p).all() for m in (head, state.ema) for p in m.parameters()):
        raise RuntimeError("Non-finite V5 weights")
    hashes = state_digest(head), state_digest(state.ema)
    if len(set(gather(hashes))) != 1:
        raise RuntimeError("DDP raw/EMA mismatch")
    return hashes


def publish(state, out, cfg, step):
    raw, ema = checked_hashes(state)
    permanent = step in permanent_steps(cfg["steps"])
    if dist.get_rank() == 0:
        path = save_checkpoint(out, step, state.ddp.module, state.optimizer, cfg, state.ema,
                               recovery=not permanent)
        log(f"saved step={step} {path}")
        if step == cfg["steps"]:
            write_json(out / "completed.json", dict(step=step, raw_sha256=raw, ema_sha256=ema))
    dist.barrier()


def train_remaining(state, out, cfg, workers, *, stop=None):
    rank, world, start = dist.get_rank(), dist.get_world_size(), state.start
    end = cfg["steps"] if stop is None else stop
    if (not start < end <= cfg["steps"] or cfg["global_batch"] != world * 16
            or cfg["action_batch"] != world):
        raise ValueError("Incorrect step range or world size")
    sampler = BalancedBatches(state.stream.indices, cfg["global_batch"], rank, world, SEED,
                              OFFSET + start, OFFSET + end, dynamic_aug=True)
    loader = DataLoader(state.stream, batch_sampler=sampler, collate_fn=samples_as_list, num_workers=workers,
                        multiprocessing_context="spawn" if workers else None)
    identity = clips = 0
    peak = 0
    started = time.monotonic()
    log(f"Continuing from {start} to {end}, lambda={cfg['action_weight']:.7g}")
    for step, samples in enumerate(loader, start + 1):
        index = action_index(OFFSET + step - 1, rank, 16)
        identity += sum(s["variant"] == 0 for s in samples)
        state.optimizer.zero_grad(set_to_none=True)
        visual, action, _ = losses(state.ddp, state.features, state.supervisor, samples, index)
        metrics = update(state.ddp.module, state.ema, state.optimizer, step, visual, action,
                         cfg["action_weight"], steps=PLAN_STEPS if cfg["local_check"] else cfg["steps"])
        clips += int(metrics["grad_norm"] > 1.0)
        free, total = torch.cuda.mem_get_info(state.features.device)
        peak = max(peak, total - free)
        if step == start + 1 or step % 50 == 0 or step == end:
            eta = (time.monotonic() - started) * (end - step) / ((step - start) * 3600)
            log(f"step {step}/{end} visual={metrics['visual']:.6g} action={metrics['action']:.6g} "
                f"grad={metrics['grad_norm']:.6g} clips={clips} lr={state.optimizer.param_groups[0]['lr']:.6g} "
                f"train_eta_h={eta:.2f}")
        if step == end:
            total_identity = sum(gather(identity))
            if total_identity * 4 != cfg["global_batch"] * (end - start):
                raise RuntimeError("Unexpected identity ratio")
        if step in permanent_steps(cfg["steps"]) or step % 345 == 0 or step == end:
            publish(state, out, cfg, step)
    peaks = gather(peak / (2 ** 30))
    if rank == 0:
        write_json(out / f"session_{start:06}_{end:06}.json",
                   dict(start_step=start, end_step=end, planned_steps=cfg["steps"], last_update=metrics,
                        clipped_updates=clips, sampled_peak_gib=peaks, identity=total_identity,
                        exposures=cfg["global_batch"] * (end - start), seconds=time.monotonic()-started))
    dist.barrier()


@contextmanager
def resumed(args, site, device):
    cfg = read_plan(args.out)
    paths = site["paths"]
    stream = CleanStream(paths["prepared_dir"], args.background, aug_profile="v3")
    inputs = verify_inputs(site, args.parent, stream, False)
    if cfg != contract(args.parent, inputs, cfg["steps"], cfg["action_weight"]):
        raise ValueError("V5 data or training contract has changed")
    torch.manual_seed(SEED)
    head = V5Head(load_head("MT-M1+", "cpu", args.parent)).train().to(device)
    frozen = frozen_digest(head)
    ema = copy.deepcopy(head).eval().requires_grad_(False)
    optimizer = optimizer_for(head)
    start = restore(args.out, cfg, head, ema, optimizer)
    hashes = (start, state_digest(head), state_digest(ema))
    if len(set(gather(hashes))) != 1 or frozen_digest(head) != frozen:
        raise RuntimeError("Inconsistent restored checkpoint")
    if start == cfg["steps"]:
        # The process may have stopped just before the completion marker.
        if dist.get_rank() == 0:
            write_json(args.out / "completed.json", dict(step=start, raw_sha256=hashes[1], ema_sha256=hashes[2]))
        dist.barrier()
        yield None, cfg
        return
    ddp = DistributedDataParallel(head, device_ids=[device.index])
    policy = load_fastwam(paths, device)
    supervisor = ActionSupervisor(policy)
    with FrozenFeatures(paths, site["runtime"]["qwen_python"], "M1+", device, inputs["features"],
                        None, dual_shallow=True, vae=policy.model.vae) as features:
        state = SimpleNamespace(ddp=ddp, ema=ema, optimizer=optimizer, stream=stream, features=features,
                                supervisor=supervisor, inputs=inputs, frozen=frozen, start=start)
        checked_hashes(state)
        yield state, cfg


def run(args, site, device):
    out = args.out
    if (out / "latest.json").exists():
        with resumed(args, site, device) as (state, cfg):
            if state is not None:
                train_remaining(state, out, cfg, args.workers)
        return
    if any((out / "checkpoints").glob("*.pt")):
        raise RuntimeError("Found checkpoints without a latest pointer")
    probe_args = SimpleNamespace(**vars(args))
    probe_args.out = out / "preflight"
    if dist.get_rank() == 0:
        probe_args.out.mkdir(parents=True, exist_ok=True)
    dist.barrier()
    with calibrated_run(probe_args, site, device, time.perf_counter()) as state:
        stats = state.stats
        if not (stats["status"] == "passed" and stats["ddp_hashes_match"] and stats["initial_v3_equal"]
                and stats["native_action_max_abs"] == 0 and stats["frozen_gradients"] == 0 and state.start == 130):
            raise RuntimeError("V5 preflight failed")
        seconds, cal = stats["seconds_per_step"], stats["calibration"]
        steps = select_steps(seconds, args.hours)
        cfg = contract(args.parent, state.inputs, steps, cal["action_weight"])
        log(f"Locked {steps} steps, saves={permanent_steps(steps)}, "
            f"estimated hours incl. evaluation and overhead={steps * seconds / 3600 + 7.5:.2f}")
        if dist.get_rank() == 0:
            write_json(out / "plan.json", dict(config=cfg, seconds_per_step=seconds, hours=args.hours,
                       calibration=cal, initial_updates=state.start, save_steps=permanent_steps(steps)))
        publish(state, out, cfg, state.start)
        train_remaining(state, out, cfg, args.workers)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--background", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--hours", type=float, default=13.0)
    args = parser.parse_args()
    args.local_smoke = None
    if args.workers < 0 or not 7.5 < args.hours < float("inf"):
        parser.error("Check workers and the total budget including 7.5h of reserves")
    os.environ.update(VLM_WAM_QWEN_BATCH="1", VLM_WAM_MEM_CLEAN_CACHE="1")
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", timeout=timedelta(minutes=45), device_id=device)
    try:
        if dist.get_world_size() != 4:
            raise ValueError("Production V5 requires four GPUs")
        run(args, load_config(args.config), device)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
