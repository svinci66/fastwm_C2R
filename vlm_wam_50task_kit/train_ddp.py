"""Train the alignment head on task-balanced, registered Clean frames with torchrun."""
import argparse
from collections import Counter
import contextlib
import copy
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from kit_config import load_config
from policy.v4 import V4_CONFIG, V4Head, near_object_robot
from policy.heads import MultiTaskHead, foreground_loss, spatial_gate_loss
from training.features import FrozenFeatures, asset_digests, digest_object, file_digest
from training.stream import BalancedBatches, CleanStream, samples_as_list


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    parser.add_argument("--mode", choices=["M1+", "B0+"])
    for key in ("global_batch", "expected_tasks", "exposures_per_task", "checkpoint_every", "refiner_channels", "seed",
                "model_width", "num_blocks", "refiner_layers", "shallow_dim"):
        parser.add_argument("--" + key, type=int)
    for key in ("lr", "final_lr", "warmup_fraction", "weight_decay", "grad_clip",
                "gate_loss_weight", "gate_pos_weight", "ema_decay"):
        parser.add_argument("--" + key, type=float)
    parser.add_argument("--ff_widths", nargs="+", type=int)
    parser.add_argument("--shallow_gate", action="store_true", help="Enable instruction-gated multi-scale shallow fusion (V2/V3)")
    parser.add_argument("--spatial_gate", action="store_true", help="Use 1-channel foreground-supervised spatial gate (V3)")
    parser.add_argument("--dual_shallow", action="store_true", help="Fuse Qwen visual blocks[5] + blocks[2] shallow features (V3)")
    parser.add_argument("--aug_profile", choices=["v1", "v2", "v3"], default="v1", help="Online Clean augmentation strength")
    parser.add_argument("--steps", type=int, help="Override the exposure-derived total for a short run")
    parser.add_argument("--stop_after_step", type=int, help="Save and stop early, preserving the full LR trajectory")
    parser.add_argument("--run_name", help="Directory basename under output_dir/training; defaults to the mode")
    parser.add_argument("--resume", nargs="?", const="latest", help="Restore latest or an explicit checkpoint")
    parser.add_argument("--v6b", action="store_true", help="Train the full state-conditioned V6-B head from scratch")
    parser.add_argument("--v4_parent", type=Path, help="Freeze the official V3 EMA and train the V4 adapter")
    parser.add_argument("--init_head", type=Path, help="Initialize head tensors only from a compatible locked checkpoint")
    parser.add_argument("--feature_cache_dir", type=Path, help="Optional shared directory for content-addressed frozen features")
    parser.add_argument("--external_bg_dir", type=Path, help="Optional natural textures for augmented Clean inputs")
    parser.add_argument("--workers", type=int, default=2, help="CPU augmentation workers per rank; 0 runs synchronously")
    args = parser.parse_args()
    cfg = load_config(args.config)
    hp = cfg["training"].copy()
    for key in hp:
        if getattr(args, key, None) is not None:
            hp[key] = getattr(args, key)
    # Record V2/V3-only fields in hp only when non-default to keep V1/V2 resume contracts exact.
    ext_defaults = dict(
        model_width=192, num_blocks=2, refiner_layers=2, shallow_dim=192,
        shallow_gate=False, spatial_gate=False, dual_shallow=False, aug_profile="v1",
        gate_loss_weight=0.0, gate_pos_weight=2.0, ema_decay=0.0,
    )
    for key, default in ext_defaults.items():
        val = getattr(args, key, None)
        if val is not None and val != default:
            hp[key] = val
    if hp.get("spatial_gate") and hp["mode"] == "M1+":
        hp["shallow_gate"] = True
    if hp.get("shallow_gate") and "shallow_dim" not in hp:
        hp["shallow_dim"] = 192
    if hp.get("gate_loss_weight", 0.0) > 0 and not (hp.get("spatial_gate") and hp["mode"] == "M1+"):
        raise ValueError("--gate_loss_weight requires --spatial_gate with --mode M1+")
    if not (0.0 <= hp.get("ema_decay", 0.0) < 1.0):
        raise ValueError("--ema_decay must be in [0, 1)")
    if args.v6b:
        from policy.v6b import V6B_CONFIG
        if (args.init_head or args.v4_parent or hp["mode"] != "M1+" or not hp.get("dual_shallow")
                or not hp.get("spatial_gate") or hp.get("gate_loss_weight", 0) <= 0 or not hp.get("ema_decay")):
            raise ValueError("V6-B requires independent initialization, dual shallow features, gate BCE and EMA")
        hp.update(V6B_CONFIG)
    if args.v4_parent:
        if args.init_head or hp.get("gate_loss_weight", 0.0) or not hp.get("ema_decay"):
            raise ValueError("V4 requires EMA, no init_head and no gate supervision")
        hp.update(V4_CONFIG)
    return args, cfg, hp


def learning_rate(step, steps, hp):
    warm = min(max(round(hp["warmup_fraction"] * steps), 1), steps)
    if step <= warm:
        return hp["lr"] * step / warm
    cosine = (1 + math.cos(math.pi * (step - warm) / (steps - warm))) / 2
    return hp["final_lr"] + (hp["lr"] - hp["final_lr"]) * cosine


def state_digest(head):
    digest = hashlib.sha256()
    for name, tensor in head.state_dict().items():
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def write_json(path, value):
    staging = path.with_suffix(".tmp")
    staging.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    staging.replace(path)


def v4_save_kind(step, steps, interval):
    if step == steps or step % interval == 0:
        return "permanent"
    if step == 50 or step % 1035 == 0:
        return "recovery"
    return None


def save_checkpoint(out, step, head, optimizer, contract, ema_head=None, *, recovery=False):
    ckpts = out / "checkpoints"
    ckpts.mkdir(exist_ok=True)
    path = out / "recovery.pt" if recovery else ckpts / f"step_{step:06}.pt"
    staging = path.with_suffix(".tmp")
    payload = dict(
        step=step,
        model=ema_head.state_dict() if ema_head is not None else head.state_dict(),
        optimizer=optimizer.state_dict(),
        config=contract,
    )
    if ema_head is not None:
        payload["raw_model"] = head.state_dict()
    torch.save(payload, staging)
    staging.replace(path)
    write_json(out / "latest.json", dict(step=step, file=path.relative_to(out).as_posix()))
    if not recovery and ("v4_parent_sha256" in contract or "v5_parent_sha256" in contract or "v6b_recipe" in contract):
        # Update the resume pointer before retiring the previous temporary file.
        (out / "recovery.pt").unlink(missing_ok=True)
    return path


def shard_contract(paths, mode, background, rank):
    shared = [None]
    if rank == 0:
        assets = asset_digests(paths, mode)
        data = file_digest(paths["prepared_dir"] / "manifest.jsonl")
        bg_digest = None
        if background:
            from data_tools.frames import texture_files
            bg_digest = digest_object({p.relative_to(background).as_posix(): file_digest(p)
                                       for p in texture_files(background)})
        shared[0] = (assets, data, bg_digest)
    dist.broadcast_object_list(shared, src=0)
    return shared[0]


def initialize_v4(head, path, contract):
    if file_digest(path) != contract["v4_parent_sha256"]:
        raise ValueError(f"Expected the official V3 step 10350 checkpoint: {path}")
    payload = torch.load(path, weights_only=True, map_location="cpu")
    previous = payload["config"]
    if payload["step"] != contract["stream_offset"] or "raw_model" not in payload:
        raise ValueError("V4 requires the completed V3 EMA checkpoint")
    for key in ("tasks", "frozen_assets_sha256", "global_batch", "seed", "aug_profile",
                "manifest_sha256", "external_textures_sha256"):
        if contract[key] != previous[key]:
            raise ValueError(f"V4 requires the V3 training inputs: {key} differs")
    head.load_state_dict(payload["model"], strict=True)
    return V4Head(head, contract["v4_limit"])


def train(args, cfg, hp, rank, world, device, out):
    paths = cfg["paths"]
    background = args.external_bg_dir or paths["external_bg_dir"]
    cache = args.feature_cache_dir or paths["feature_cache_dir"]
    aug_profile = hp.get("aug_profile", "v1")
    stream = CleanStream(paths["prepared_dir"], background, aug_profile=aug_profile)
    tasks = stream.tasks
    if not tasks or len(tasks) != hp["expected_tasks"]:
        raise ValueError(f"Prepared training data contains {len(tasks)} tasks, expected {hp['expected_tasks']}: {tasks}")
    batch = hp["global_batch"]
    if batch <= 0 or batch % 4 or batch % world:
        raise ValueError("global_batch must be a positive multiple of four and the world size")
    budget = len(tasks) * hp["exposures_per_task"]
    if args.steps is None and (budget % batch or hp["exposures_per_task"] % 4):
        raise ValueError("The chosen exposure budget must support exact batches and a 25/75 split per task")
    steps = args.steps if args.steps is not None else budget // batch
    end = args.stop_after_step if args.stop_after_step is not None else steps
    if not (1 <= end <= steps) or hp["checkpoint_every"] < 1 or args.workers < 0:
        raise ValueError("Invalid training length, checkpoint interval or worker count")
    if args.resume and args.init_head:
        raise ValueError("Choose either resume or init_head")
    assets, data_hash, bg_hash = shard_contract(paths, hp["mode"], background, rank)
    contract = {k: v for k, v in hp.items() if k != "checkpoint_every"}
    contract.update(tasks=tasks, steps=steps, manifest_sha256=data_hash,
                    frozen_assets_sha256=assets, external_textures_sha256=bg_hash)
    torch.manual_seed(hp["seed"])
    head = MultiTaskHead(
        hp["mode"],
        hp["refiner_channels"],
        hp["ff_widths"],
        model_width=hp.get("model_width", 192),
        num_blocks=hp.get("num_blocks", 2),
        refiner_layers=hp.get("refiner_layers", 2),
        shallow_gate=hp.get("shallow_gate", False),
        shallow_dim=hp.get("shallow_dim", 192),
        spatial_gate=hp.get("spatial_gate", False),
        dual_shallow=hp.get("dual_shallow", False),
    )
    v6b = "v6b_recipe" in contract
    if v6b:
        from policy.v6b import StateTransform, V6BHead, check_training_inputs
        if hp["expected_tasks"] == 46:
            check_training_inputs(contract)
        transform = StateTransform(paths["dataset_stats"])
        head = V6BHead(head, contract["v6b_limit"])
        if rank == 0:
            print(f"[V6-B] All {sum(p.numel() for p in head.parameters()):,} head parameters trainable, "
                  f"resume={args.resume}, steps={steps}, visual + spatial BCE", flush=True)
    v4 = args.v4_parent is not None
    if v4:
        head = initialize_v4(head, args.v4_parent, contract)
        parent_digest = state_digest(head.parent)
    head.to(device)
    if args.init_head:
        head.load_state_dict(torch.load(args.init_head, weights_only=True, map_location="cpu")["model"], strict=True)
    ema_decay = float(hp.get("ema_decay", 0.0))
    ema_head = copy.deepcopy(head).eval().requires_grad_(False) if ema_decay > 0.0 else None
    ddp = DistributedDataParallel(head, device_ids=[device.index])
    trainable = [p for p in ddp.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=hp["lr"], weight_decay=hp["weight_decay"])
    if {id(p) for g in optimizer.param_groups for p in g["params"]} != {id(p) for p in head.parameters() if p.requires_grad}:
        raise RuntimeError("Optimizer must contain exactly the trainable alignment head parameters")
    start = 0
    if args.resume:
        path = out / json.loads((out / "latest.json").read_text())["file"] if args.resume == "latest" else Path(args.resume)
        checkpoint = torch.load(path, weights_only=True, map_location="cpu")
        if checkpoint["config"] != contract:
            raise ValueError("Checkpoint training contract differs from the current settings or data")
        if ema_head is not None:
            if "raw_model" not in checkpoint:
                raise ValueError("EMA resume requires raw_model in checkpoint")
            head.load_state_dict(checkpoint["raw_model"], strict=True)
            ema_head.load_state_dict(checkpoint["model"], strict=True)
        else:
            head.load_state_dict(checkpoint["model"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        start = checkpoint["step"]
        if (out / "latest.json").exists():
            latest = json.loads((out / "latest.json").read_text())
            if latest["step"] > start:
                raise ValueError("This run is newer than the requested checkpoint. Use a fresh --run_name to branch.")
        if start >= end:
            raise ValueError(f"Checkpoint step {start} is already at or beyond requested step {end}")
        if any(int(optimizer.state[p]["step"]) != start for p in trainable):
            raise ValueError("Optimizer step disagrees with the saved model")
        del checkpoint
    elif (out / "latest.json").exists():
        raise FileExistsError("This run already contains a checkpoint; set --resume or change --run_name")
    offset = hp.get("stream_offset", 0)
    if v4:
        if state_digest(head.parent) != parent_digest or state_digest(ema_head.parent) != parent_digest:
            raise ValueError("Restored V4 contains a modified V3 parent")
        if rank == 0:
            print(f"[V4] verified V3 EMA, {len(tasks)} tasks, trainable={sum(p.numel() for p in trainable)} "
                  f"start={start} end={end} stream_offset={offset}", flush=True)
    sampler = BalancedBatches(stream.indices, batch, rank, world, hp["seed"], start + offset, end + offset,
                              dynamic_aug=(aug_profile in ("v2", "v3")))
    loader = DataLoader(stream, batch_sampler=sampler, collate_fn=samples_as_list, num_workers=args.workers,
                        multiprocessing_context="spawn" if args.workers else None)
    before = state_digest(head)
    session_counts = Counter()
    sampled_gpu_peak = 0
    torch.cuda.reset_peak_memory_stats(device)
    began = time.monotonic()
    gate_loss_weight = float(hp.get("gate_loss_weight", 0.0))
    gate_pos_weight = float(hp.get("gate_pos_weight", 2.0))
    use_gate_loss = bool(hp.get("spatial_gate") and hp["mode"] == "M1+" and gate_loss_weight > 0.0)
    dual_shallow = bool(hp.get("dual_shallow") and hp["mode"] == "M1+")
    with FrozenFeatures(paths, cfg["runtime"]["qwen_python"], hp["mode"], device, assets, cache,
                        dual_shallow=dual_shallow) as frozen:
        for step, samples in enumerate(loader, start + 1):
            optimizer.zero_grad(set_to_none=True)
            lr = learning_rate(step, steps, hp)
            optimizer.param_groups[0]["lr"] = lr
            inputs, target, foreground = frozen.batch(samples)
            if v6b:
                inputs["state"] = transform([s["state"] for s in samples], device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if v4:
                    parts = ddp(**inputs, return_parts=True)
                    prediction = parts["z_hat"]
                elif use_gate_loss:
                    prediction, gate_logits = ddp(**inputs, return_gate_logits=True)
                else:
                    prediction = ddp(**inputs)
                    gate_logits = None
            mse_loss = foreground_loss(prediction, target, foreground)
            if v4:
                if step == 1 and not torch.equal(prediction, parts["mixed"]):
                    raise RuntimeError("V4 must start at exactly the frozen V3 prediction")
                entities = torch.stack([torch.from_numpy(s["entities"]) for s in samples]).to(device)
                focus = near_object_robot(entities)
                # foreground_loss uses 1 + 3 * mask. Add extra weight only near both entities.
                focused = foreground_loss(prediction, target, foreground + (hp["v4_focus_weight"] / 3) * focus)
                anchor = parts["delta"].square().mean()
                loss = focused + hp["v4_anchor_weight"] * anchor
                with torch.no_grad():
                    parent_mse = foreground_loss(parts["mixed"], target, foreground)
                g_loss = mse_loss.new_zeros(())
            elif use_gate_loss:
                g_loss = spatial_gate_loss(gate_logits, foreground, pos_weight=gate_pos_weight)
                loss = mse_loss + gate_loss_weight * g_loss
            else:
                g_loss = mse_loss.new_zeros(())
                loss = mse_loss
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(trainable, hp["grad_clip"], error_if_nonfinite=True)
            if any(p.grad is None for p in trainable) or any(p.grad is not None for p in frozen.vae.parameters()):
                raise RuntimeError("Expected gradients on all trainable head tensors and zero Wan VAE gradients")
            optimizer.step()
            if ema_head is not None:
                eff_decay = min(ema_decay, (1.0 + step) / (10.0 + step))
                with torch.no_grad():
                    for ep, p in zip(ema_head.parameters(), head.parameters(), strict=True):
                        if p.requires_grad:
                            ep.lerp_(p.detach(), 1.0 - eff_decay)
            free, total = torch.cuda.mem_get_info(device)
            sampled_gpu_peak = max(sampled_gpu_peak, total - free)
            session_counts["exposures"] += len(samples)
            session_counts["identity"] += sum(s["variant"] == 0 for s in samples)
            metrics = torch.stack((mse_loss.detach(), g_loss.detach(), norm.detach())).float()
            if v4:
                metrics = torch.cat((metrics, torch.stack((parent_mse, anchor.detach(), focus.mean(), loss.detach()))))
            dist.all_reduce(metrics, op=dist.ReduceOp.SUM)
            loss_value, gate_value, norm_value, *extra = (metrics / world).tolist()
            if rank == 0 and (step == start + 1 or step % 50 == 0 or step == end):
                g_str = f"  gate_bce={gate_value:.5f}" if use_gate_loss else ""
                if v4:
                    parent_value, drift, area, objective = extra
                    eta = (time.monotonic() - began) * (steps - step) / (step - start) / 3600
                    g_str = (f" v3_mse={parent_value:.6f} delta_rms={math.sqrt(drift):.6f}"
                             f" focus={area:.5f} objective={objective:.6f} eta_h={eta:.2f}")
                if v6b:
                    eta = (time.monotonic() - began) * (steps - step) / (step - start) / 3600
                    g_str += f" train_eta_h={eta:.2f}"
                print(f"step {step}/{steps}  weighted_mse={loss_value:.6f}{g_str}  grad_norm={norm_value:.5f}  lr={lr:.8f}", flush=True)
            kind = v4_save_kind(step, steps, hp["checkpoint_every"]) if v4 or v6b else None
            if kind or step == end or (not v4 and step % hp["checkpoint_every"] == 0):
                if v4 and (state_digest(head.parent) != parent_digest or state_digest(ema_head.parent) != parent_digest):
                    raise RuntimeError("Frozen V3 weights changed")
                if rank == 0:
                    saved = save_checkpoint(out, step, head, optimizer, contract, ema_head=ema_head,
                                            recovery=(v4 or v6b) and kind != "permanent")
                    if v4 or v6b:
                        print(f"[{'V4' if v4 else 'V6-B'}] saved step={step} {saved}", flush=True)
                dist.barrier()
        after = state_digest(head)
        ema_after = state_digest(ema_head) if ema_head is not None else None
        result = dict(rank=rank, **session_counts, **frozen.counts, qwen=frozen.qwen.metrics if frozen.qwen else None,
                      vae_parameters=sum(p.numel() for p in frozen.vae.parameters()), vae_grad_tensors=0,
                      head_trainable_parameters=sum(p.numel() for p in head.parameters() if p.requires_grad),
                      parameters_with_grad=sum(p.grad is not None for p in head.parameters()),
                      sampled_whole_gpu_used_peak_bytes=sampled_gpu_peak,
                      trainer_peak_allocated_bytes=torch.cuda.max_memory_allocated(device), gpu=torch.cuda.get_device_name(device),
                      head_sha256_before=before, head_sha256_after=after, ema_sha256_after=ema_after,
                      elapsed_seconds=time.monotonic()-began)
    reports = [None] * world
    dist.all_gather_object(reports, result)
    if rank == 0:
        if len({r["head_sha256_after"] for r in reports}) != 1 or len({r["ema_sha256_after"] for r in reports}) != 1:
            raise RuntimeError("DDP rank weights diverged")
        exposures = sum(r["exposures"] for r in reports)
        identities = sum(r["identity"] for r in reports)
        if exposures != (end - start) * batch or identities * 4 != exposures:
            raise RuntimeError("Distributed exposure count or identity ratio differs from the schedule")
        summary = dict(start_step=start, end_step=end, planned_steps=steps, resumed=bool(args.resume), mode=hp["mode"],
                       global_batch=batch, world_size=world, tasks=tasks, feature_cache_enabled=bool(cache),
                       exposures=exposures, identity=identities, augmented=exposures-identities,
                       optimizer_restored_at_step=start if args.resume else None,
                       final_weighted_mse=loss_value, final_gate_bce=gate_value if use_gate_loss else None,
                       final_grad_norm=norm_value, ema_decay=ema_decay, ranks=reports)
        if v4:
            summary.update(v4_parent_sha256=hp["v4_parent_sha256"], frozen_parent_digest=parent_digest,
                           final_v3_weighted_mse=extra[0], final_delta_rms=math.sqrt(extra[1]),
                           final_focus_mean=extra[2], final_objective=extra[3])
        write_json(out / f"session_{start:06}_{end:06}.json", summary)


def main():
    args, cfg, hp = options()
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    try:
        rank, world = dist.get_rank(), dist.get_world_size()
        run = args.run_name or hp["mode"]
        if Path(run).name != run or run in (".", ".."):
            raise ValueError("run_name must be a directory basename")
        out = cfg["paths"]["output_dir"] / "training" / run
        with contextlib.ExitStack() as stack:
            if rank == 0:
                out.mkdir(parents=True, exist_ok=True)
                lock = stack.enter_context((out / ".train.lock").open("a"))
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            dist.barrier()
            train(args, cfg, hp, rank, world, device, out)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
