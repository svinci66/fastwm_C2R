"""V3-matched L, Rz and Rp training. Each run starts from seed 17, never A weights."""
import argparse
import contextlib
from collections import defaultdict
import copy
import hashlib
import fcntl
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
from types import ModuleType

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "vlm_wam_50task_kit")]
# KIT imports OpenCV in materials.py at module load, but the CPU-only checks
# read only JSON, hashes and sampler indices. Some CPU images lack libGL.
_CV_ERROR = None
try:
    import cv2
except (ImportError, OSError) as exc:
    _CV_ERROR = str(exc)
    old_cv = sys.modules.get("cv2")
    sys.modules["cv2"] = ModuleType("cv2")
    try:
        from data_tools.frames import load_sample, records, texture_files
    finally:
        if old_cv is None:
            sys.modules.pop("cv2", None)
        else:
            sys.modules["cv2"] = old_cv
else:
    from data_tools.frames import load_sample, records, texture_files
from kit_config import load_config
from policy.encoders import encode_wan
from policy.heads import foreground_loss, spatial_gate_loss
from policy.v4 import V3_SHA256
from train_ddp import learning_rate, state_digest, write_json
from training.features import FrozenFeatures, asset_digests, digest_object, file_digest
from training.stream import BalancedBatches, samples_as_list
import model
import train_state as state

ARMS = ("L", "Rz", "Rp")
A_CONFIG = "fb6f3c361944c5a08aafa1d301cb4c7e45bdebfa95f8f439c5ee97cb23022474"
A_INIT = "5f9870c65cc3aee7283040a2e71d913580c80af8f2df52ddf8f941a9195df9ef"


def require_augmentation():
    if _CV_ERROR is not None:
        raise RuntimeError(f"Smoke and training require working OpenCV: {_CV_ERROR}")


def recipe(reference, paths):
    if file_digest(reference) != V3_SHA256:
        raise ValueError("Expected the original V3 A checkpoint")
    hp = torch.load(reference, map_location="cpu", mmap=True, weights_only=True)["config"]
    if digest_object(hp) != A_CONFIG or asset_digests(paths, "M1+") != hp["frozen_assets_sha256"]:
        raise ValueError("V3 A recipe or frozen Qwen / Wan weights changed")
    return hp


def initialized(arm):
    torch.manual_seed(17)
    head = model.InterfaceHead(arm)
    if (sum(p.numel() for p in head.shared.parameters()) != 9929700
            or state_digest(head.shared) != A_INIT or (head.decoder is None) != (arm == "L")
            or not all(p.requires_grad for p in head.parameters())):
        raise ValueError(f"Unexpected V3 initialization or trainable tensors in {arm}")
    return head


def verify_schedule(rows):
    pools = defaultdict(list)
    for i, row in enumerate(rows):
        pools[row["task"]].append(i)
    order = hashlib.sha256()
    sampler = BalancedBatches([pools[t] for t in sorted(pools)], 64, 0, 1, 17, 0, 10350, dynamic_aug=True)
    for batch in sampler:
        order.update(np.asarray(batch, dtype="<i8").tobytes())
    # Computed on the full V3 manifest, using the KIT row index, variant and augmentation epoch.
    if order.hexdigest() != "5645ca0f87365318b9611f0c87bdaa08926f8707a58d8f017eeac7210167bb06":
        raise ValueError("V3 ordered sampler coordinates changed")
    return order.hexdigest()


def preflight(paths, reference, *, verify_files=True):
    hp = recipe(reference, paths)
    root, background = paths["prepared_dir"], paths["external_bg_dir"]
    if file_digest(root / "manifest.jsonl") != hp["manifest_sha256"]:
        raise ValueError("Formal training requires the full archived V3 manifest")
    train, holdout = records(root), records(root, "holdout")
    episodes = {(r["task"], r["episode"]) for r in train}
    if (len(train) != 24744 or len(episodes) != 2062 or sorted({t for t, _ in episodes}) != hp["tasks"]
            or not holdout or episodes.intersection((r["task"], r["episode"]) for r in holdout)):
        raise ValueError("Unexpected V3 training/holdout split")
    if verify_files:
        for row in train + holdout:
            if file_digest(root / row["file"]) != row["file_sha256"]:
                raise ValueError(f"Corrupt frame {row['file']}")
    if not background:
        raise ValueError("Set VLM_WAM_EXTERNAL_BG_DIR to the V3 texture directory")
    textures = texture_files(background)
    if len(textures) != 1606 or digest_object({
            p.relative_to(background).as_posix(): file_digest(p) for p in textures
    }) != hp["external_textures_sha256"]:
        raise ValueError("Expected all 1,606 V3 external textures, in the original order")
    initialized("L")
    decoder_hash = state_digest(initialized("Rz").decoder)
    if decoder_hash != state_digest(initialized("Rp").decoder):
        raise ValueError("Decoder initialization differs across RGB arms")
    return dict(**hp, shared_init_sha256=A_INIT, decoder_init_sha256=decoder_hash, gate_pos_weight=2.0,
                train_frames=len(train), train_trajectories=len(episodes), external_textures=len(textures),
                holdout_frames=len(holdout), sampler_sha256=verify_schedule(train))


def features(cfg, hp, device):
    # Identical Qwen batching even when Wan backprop requires smaller microbatches.
    os.environ.update(VLM_WAM_QWEN_BATCH="8", VLM_WAM_MEM_CLEAN_CACHE="1")
    return FrozenFeatures(cfg["paths"], cfg["runtime"]["qwen_python"], "M1+", device,
                          hp["frozen_assets_sha256"], None, dual_shallow=True)


def objective(head, arm, inputs, target, foreground, samples, vae):
    if set(inputs) != {"q", "shallow", "shallow_early"}:
        raise ValueError("Only current observation and instruction features may reach the predictor")
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=target.is_cuda):
        prediction, gate = head(**inputs)
    if arm == "Rp":
        pixels = torch.stack([model.clean_rgb(s["clean"], target.device) for s in samples])
        rec = model.pixel_loss(prediction, pixels, foreground)
    else:
        z = prediction if arm == "L" else model.encode_rgb(vae, prediction)
        rec = foreground_loss(z, target, foreground)
    return rec, spatial_gate_loss(gate, foreground, pos_weight=2.0), prediction


def adam(head, hp):
    return torch.optim.AdamW(head.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])


def update(head, ema, optimizer, hp, step):
    norm = torch.nn.utils.clip_grad_norm_(head.parameters(), hp["grad_clip"], error_if_nonfinite=True)
    if any(p.grad is None for p in head.parameters()):
        raise RuntimeError("A trainable parameter did not receive a gradient")
    optimizer.param_groups[0]["lr"] = learning_rate(step, hp["steps"], hp)
    optimizer.step()
    # Preserve train_ddp.py's early EMA ramp as well as the terminal 0.999 decay.
    decay = min(hp["ema_decay"], (1.0 + step) / (10.0 + step))
    with torch.no_grad():
        for ep, p in zip(ema.parameters(), head.parameters(), strict=True):
            ep.lerp_(p, 1.0 - decay)
    return norm


def frozen_check(frozen):
    if (any(p.requires_grad or p.grad is not None for p in frozen.vae.parameters())
            or frozen.qwen.metrics["trainable_parameters"] or frozen.qwen.metrics["grad_tensors"]):
        raise RuntimeError("Unexpected gradients in a frozen module")


def restart_check(path, arm, head, hp):
    """Exercise the production serializer and AdamW/EMA with an identical fixed gradient.

    Only disposable weights are updated. No holdout-derived state enters a training arm.
    """
    config = dict(arm=arm, world=1, steps=hp["steps"])
    ema = copy.deepcopy(head).requires_grad_(False)
    optimizer = adam(head, hp)
    update(head, ema, optimizer, hp, 1)
    marker = state.empty_stream()
    state.checkpoint(path, config, 1, head, ema, optimizer, [marker])
    replica = copy.deepcopy(head)
    replica_ema = copy.deepcopy(ema)
    with torch.no_grad():
        for p in [*replica.parameters(), *replica_ema.parameters()]:
            p.zero_()
    new_optimizer = adam(replica, hp)
    if state.restore(path, config, replica, replica_ema, new_optimizer, 0) != (1, marker):
        raise RuntimeError("Restart step or rank sampler state mismatch")
    for p, other in zip(head.parameters(), replica.parameters(), strict=True):
        other.grad = p.grad.clone()
    update(head, ema, optimizer, hp, 2)
    update(replica, replica_ema, new_optimizer, hp, 2)
    if state_digest(head) != state_digest(replica) or state_digest(ema) != state_digest(replica_ema):
        raise RuntimeError("Raw or EMA weights differ after restart with identical gradients")
    return dict(raw_sha256=state_digest(head), ema_sha256=state_digest(ema), fixed_gradient_replay=True)


def grad_norm(parameters):
    return float(torch.linalg.vector_norm(torch.stack([p.grad.float().norm() for p in parameters])))


def check_rank_batch(cfg, frozen, device, micro):
    """Use one rank's worth of held-out images. No optimizer step or training state."""
    root = cfg["paths"]["prepared_dir"]
    samples = []
    for row, variant in zip(records(root, "holdout")[:8], (0, 1, 2, 3) * 2, strict=True):
        sample = load_sample(root, row, variant, cfg["paths"]["external_bg_dir"], "v3")
        samples.append(dict(sample, variant=variant))
    batch = frozen.batch(samples)
    result = dict(micro=micro, samples=len(samples), arms={})
    for arm in ARMS:
        head = initialized(arm).to(device)
        rec, gate = backward_batch(head, arm, *batch, samples, frozen.vae, micro).tolist()
        norm = grad_norm(head.parameters())
        if not math.isfinite(rec + gate + norm) or norm <= 0:
            raise RuntimeError(f"Invalid accumulated gradient for {arm}")
        frozen_check(frozen)
        result["arms"][arm] = dict(rec=rec, gate=gate, grad_norm=norm)
        del head
    return result


def smoke(cfg, hp, out, micro=2):
    require_augmentation()
    root = cfg["paths"]["prepared_dir"]
    row = records(root, "holdout")[0]
    if file_digest(root / row["file"]) != row["file_sha256"]:
        raise ValueError("Corrupt Clean holdout observation")
    # A V3 synthetic variant of a held-out frame. The original image stays on the target side.
    sample = load_sample(root, row, 1, cfg["paths"]["external_bg_dir"], "v3")
    sample["variant"] = 1
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    result = dict(row=row, variant=1, gpu=torch.cuda.get_device_name(), arms={},
                  frozen_assets_sha256=hp["frozen_assets_sha256"], shared_init_sha256=A_INIT)
    with features(cfg, hp, device) as frozen:
        inputs, target, mask = frozen.batch([sample])
        old = encode_wan(frozen.vae, sample["clean"], device).unsqueeze(0)
        pixels = model.clean_rgb(sample["clean"], device).unsqueeze(0).requires_grad_(True)
        new = model.encode_rgb(frozen.vae, pixels)
        result["max_clean_encoding_error"] = float((new.detach().float() - old.float()).abs().max())
        if (not new.requires_grad or not torch.equal(new, old) or not torch.equal(target, old)
                or not torch.isfinite(old).all()):
            raise RuntimeError(f"Clean encoder parity failed: {result['max_clean_encoding_error']}")
        del new, pixels
        decoder = None
        for arm in ARMS:
            head = initialized(arm).to(device)
            if head.decoder is not None:
                current = state_digest(head.decoder)
                if decoder and decoder != current:
                    raise RuntimeError("Different RGB initializations")
                decoder = current
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.monotonic()
            rec, gate, prediction = objective(head, arm, inputs, target, mask, [sample], frozen.vae)
            prediction.retain_grad()
            rec.backward()  # deliberately exclude gate BCE from this diagnostic
            torch.cuda.synchronize()
            stats = dict(forward_backward_seconds=time.monotonic()-start,
                         peak_trainer_bytes=torch.cuda.max_memory_allocated(),
                         rec=rec.item(), gate=gate.item(), prediction_grad=float(prediction.grad.float().norm()),
                         shared_grad=grad_norm(head.shared.parameters()),
                         trainable_parameters=sum(p.numel() for p in head.parameters()))
            checks = [stats["prediction_grad"], stats["shared_grad"]]
            if head.decoder is not None:
                stats["decoder_grad"] = grad_norm(head.decoder.parameters())
                stats["decoder_init_sha256"] = decoder
                checks.append(stats["decoder_grad"])
                model.save_rgb(out / f"smoke_{arm}.png", prediction.detach())
            if not all(math.isfinite(x) and x > 0 for x in checks):
                raise RuntimeError(f"{arm} reconstruction gradient failed: {stats}")
            frozen_check(frozen)
            stats["vae_grad_tensors"] = stats["qwen_grad_tensors"] = 0
            with tempfile.TemporaryDirectory(dir=out) as temp:
                stats["resume"] = restart_check(Path(temp), arm, head, hp)
            result["arms"][arm] = stats
            print(f"[smoke] {arm} {stats}", flush=True)
            del head, prediction, rec, gate
        result["rank_batch"] = check_rank_batch(cfg, frozen, device, micro)
    write_json(out / "smoke.json", result)
    print(f"[smoke] Clean encoder, reconstruction gradients and restart passed: {out}", flush=True)


def backward_batch(ddp, arm, inputs, target, foreground, samples, vae, micro):
    # Accumulate weighted means. DDP synchronizes only on the last backward.
    n = len(samples)
    if n % micro:
        raise ValueError("Microbatch must divide the per-rank batch")
    metrics = torch.zeros(2, device=target.device)
    for pos in range(0, n, micro):
        idx = slice(pos, pos + micro)
        with ddp.no_sync() if idx.stop < n and hasattr(ddp, "no_sync") else contextlib.nullcontext():
            rec, gate, _ = objective(ddp, arm, {k: t[idx] for k, t in inputs.items()},
                                     target[idx], foreground[idx], samples[idx], vae)
            ((rec + 0.05 * gate) * (micro / n)).backward()
            metrics += torch.stack((rec.detach(), gate.detach())) * (micro / n)
    return metrics


@torch.no_grad()
def held_out(out, step, cfg, frozen, arm, ema):
    """A fixed diagnostic on a Clean holdout variant. No checkpoint selection."""
    root = cfg["paths"]["prepared_dir"]
    row = records(root, "holdout")[0]
    sample = load_sample(root, row, 1, cfg["paths"]["external_bg_dir"], "v3")
    sample["variant"] = 1
    rec, gate, prediction = objective(ema, arm, *frozen.batch([sample]), [sample], frozen.vae)
    folder = out / "holdout" / f"{step:06}"
    folder.mkdir(parents=True, exist_ok=True)
    if arm != "L":
        model.save_rgb(folder / "prediction.png", prediction)
    write_json(folder / "metrics.json", dict(step=step, arm=arm, row=row, variant=1,
                                              rec=rec.item(), gate=gate.item()))


def gather(value):
    items = [None] * dist.get_world_size()
    dist.all_gather_object(items, value)
    return items


def locked_contract(out, contract, arm):
    path = out.parent / "contract.json"
    if arm == "L" and not path.exists():
        write_json(path, contract)
    if json.loads(path.read_text()) != contract:
        raise ValueError("Training inputs, runtime or microbatch differ from L")


def publish(out, hp, head, ema, optimizer, step, stream_state, frozen, cfg, *, resumed_final=False):
    all_states = gather(stream_state)
    digests = gather((state_digest(head), state_digest(ema)))
    if len(set(digests)) != 1:
        raise RuntimeError("DDP ranks diverged")
    trace = state.summary(all_states, hp["tasks"], step)
    if dist.get_rank() == 0:
        state.verify_trace(out, hp["arm"], trace)
        if step in (50, hp["steps"]):
            held_out(out, step, cfg, frozen, hp["arm"], ema)
        if resumed_final:
            info = json.loads((out / "latest.json").read_text())
        else:
            info = state.checkpoint(out, hp, step, head, ema, optimizer, all_states)
        if step == hp["steps"]:
            write_json(out / "summary.json", dict(
                **trace, arm=hp["arm"], config=hp, final_checkpoint=info, exposures=64 * step,
                raw_sha256=digests[0][0], ema_sha256=digests[0][1],
                trainable_parameters=sum(p.numel() for p in head.parameters()),
                vae_grad_tensors=0, qwen_grad_tensors=0))
        print(f"[{hp['arm']}] saved {info}", flush=True)
    dist.barrier()


def verify_registration(root, hp, micro):
    plan = json.loads((root / "plan.json").read_text())
    if (plan["run"] != root.name or plan["micro"] != micro or plan["A_is_L"]
            or plan["training"]["world"] != 8 or plan["training"]["qwen_batch"] != 8
            or json.loads((root / "training_inputs.json").read_text()) != hp):
        raise ValueError("Training settings or assets differ from CPU preflight")


def fit(args, cfg, device, out):
    require_augmentation()
    rank, world, arm = dist.get_rank(), dist.get_world_size(), args.mode
    paths = cfg["paths"]
    # Full file validation is done by CPU preflight. Re-hash the recipe, manifest and
    # texture bank per launch. Compare the actual decoded inputs/targets at each save.
    verified = [preflight(paths, args.reference, verify_files=False) if rank == 0 else None]
    if rank == 0:
        verify_registration(out.parents[1], verified[0], args.micro)
    dist.broadcast_object_list(verified, src=0)
    hp = verified[0]
    stream = state.TrackedStream(paths["prepared_dir"], paths["external_bg_dir"], "v3")
    if stream.tasks != hp["tasks"]:
        raise ValueError("Wrong training tasks")
    head = initialized(arm).to(device)
    ddp = DistributedDataParallel(head, device_ids=[device.index])
    ema = copy.deepcopy(head).eval().requires_grad_(False)
    optimizer = adam(head, hp)
    with features(cfg, hp, device) as frozen:
        hp = dict(**hp, micro=args.micro, world=world, plan_sha256=file_digest(out.parents[1] / "plan.json"),
                  run=out.parents[1].name, frozen_runtime=frozen.identity, qwen_batch=8,
                  opencv_version=cv2.__version__, numpy_version=np.__version__)
        contracts = gather(digest_object(hp))
        if len(set(contracts)) != 1:
            raise ValueError("DDP ranks do not share an identical training contract")
        if rank == 0:
            locked_contract(out, hp, arm)
        hp["arm"] = arm
        start, tracked = state.restore(out, hp, head, ema, optimizer, rank)
        if len(set(gather(start))) != 1:
            raise ValueError("Ranks loaded different recovery steps")
        if start:
            trace = state.summary(gather(tracked), stream.tasks, start)
            if rank == 0:
                state.verify_trace(out, arm, trace)
        end = hp["steps"]
        if start == end:
            if not gather((out / "summary.json").exists())[0]:
                publish(out, hp, head, ema, optimizer, end, tracked, frozen, cfg, resumed_final=True)
            return
        sampler = BalancedBatches(stream.indices, 64, rank, world, 17, start, end, dynamic_aug=True)
        loader = DataLoader(stream, batch_sampler=sampler, num_workers=args.workers, collate_fn=samples_as_list,
                            multiprocessing_context="spawn" if args.workers else None,
                            generator=torch.Generator().manual_seed(17))
        began = time.monotonic()
        torch.cuda.reset_peak_memory_stats(device)
        for step, samples in enumerate(loader, start + 1):
            if len(samples) != 8:
                raise ValueError("Expected exactly 8 samples on each of 8 ranks")
            tracked = state.advance(tracked, samples)
            optimizer.zero_grad(set_to_none=True)
            metrics = backward_batch(ddp, arm, *frozen.batch(samples), samples, frozen.vae, args.micro)
            identity = sum(s["variant"] == 0 for s in samples)
            totals = torch.cat((metrics, metrics.new_tensor([identity])))
            dist.all_reduce(totals, op=dist.ReduceOp.SUM)
            rec, bce, count = totals.tolist()
            if count != 16 or not math.isfinite(rec + bce):
                raise ValueError("Expected a finite loss, 16 original observations and 48 variants")
            norm = update(head, ema, optimizer, hp, step)
            frozen_check(frozen)
            if rank == 0 and (step == start + 1 or step % 50 == 0 or step == end):
                elapsed = time.monotonic() - began
                progress = dict(arm=arm, step=step, steps=end, elapsed_seconds=elapsed,
                                session_steps=step-start, eta_hours=elapsed*(end-step)/(step-start)/3600,
                                lr=optimizer.param_groups[0]["lr"], rec=rec/world, gate=bce/world,
                                loss=(rec+0.05*bce)/world, grad_norm_preclip=norm.item(),
                                shared_grad_postclip=grad_norm(head.shared.parameters()),
                                decoder_grad_postclip=grad_norm(head.decoder.parameters()) if head.decoder else None,
                                trainer_peak_bytes=torch.cuda.max_memory_allocated(device),
                                qwen_peak_bytes=frozen.qwen.metrics["peak_allocated_bytes"])
                write_json(out / "progress.json", progress)
                print(json.dumps(progress, allow_nan=False), flush=True)
            if step == 50 or step % 250 == 0 or step == end:
                publish(out, hp, head, ema, optimizer, step, tracked, frozen, cfg)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("smoke", "preflight", *ARMS))
    p.add_argument("--reference", type=Path, required=True, help="V3 A step_010350.pt")
    p.add_argument("--micro", type=int, choices=(1, 2, 4, 8), default=2)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    cfg = load_config()
    paths = cfg["paths"]
    if args.mode == "preflight":
        print(json.dumps(preflight(paths, args.reference), indent=2))
        return
    require_augmentation()
    if not paths["output_dir"].name.startswith("interface_v1_") or args.workers < 0:
        raise ValueError("Use an isolated interface_v1_<run_id> output and a nonnegative worker count")
    out = paths["output_dir"] / "training"
    if args.mode == "smoke":
        out.mkdir(parents=True, exist_ok=True)
        with (out / ".smoke.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            smoke(cfg, recipe(args.reference, paths), out, args.micro)
        return
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    try:
        if dist.get_world_size() != 8 or int(os.environ["LOCAL_WORLD_SIZE"]) != 8:
            raise ValueError("Formal fits require a single node with 8 GPUs")
        out = out / args.mode
        with contextlib.ExitStack() as stack:
            if dist.get_rank() == 0:
                out.mkdir(parents=True, exist_ok=True)
                lock = stack.enter_context((out.parent / ".train.lock").open("a"))
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            dist.barrier()
            fit(args, cfg, device, out)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
