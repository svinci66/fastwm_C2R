"""Clean-only V5 optimization and gradient calibration shared by the preflight and later runs."""
import hashlib
import math

import numpy as np
import torch
import torch.distributed as dist

from policy.heads import foreground_loss
from policy.v5 import V5_CONFIG, normalized_states
from train_ddp import learning_rate

SEED, PLAN_STEPS, OFFSET = 17, 8280, V5_CONFIG["stream_offset"]
LR_OLD, LR_NEW = 3e-5, 3e-4
EMA_DECAY = 0.999
TARGET_RATIO = 0.2
WARMUP_STEPS = round(PLAN_STEPS * 0.05)  # identical prefix for all measured budgets


def action_index(step, rank, local_batch):
    """Draw one uniform local sample, independently of augmentation and loader timing."""
    return int(np.random.default_rng([SEED, step, rank, 501]).integers(local_batch))


def frozen_digest(head):
    digest = hashlib.sha256()
    for name, value in head.named_parameters():
        if not value.requires_grad:
            digest.update(name.encode())
            digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


@torch.no_grad()
def state_activity(head, states):
    """Check that small state updates survive BF16 rounding. No action rollout or training."""
    with torch.autocast(states.device.type, dtype=torch.bfloat16):
        scales = head.channel_scales(states).to(torch.bfloat16)
    return dict(nonidentity_fraction=float((scales != 1).float().mean()),
                different_after_state_roll=float((scales != scales.roll(1, dims=0)).float().mean()),
                mean_abs_change=float((scales.float() - 1).abs().mean()))


def losses(head, features, supervisor, samples, index, *, check=False):
    inputs, target, foreground = features.batch(samples)
    state = normalized_states(supervisor.policy, [s["state"] for s in samples])
    if check:
        # Keep no-grad casts out of the autocast cache used for the trainable layers.
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            baseline = head.parent(**inputs)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        prediction = head(**inputs, state=state)
    if check and not torch.equal(baseline, prediction):
        raise RuntimeError("V5 must start at exactly the V3 EMA output")
    visual = foreground_loss(prediction, target, foreground)
    selected = slice(index, index + 1)
    action, parity = supervisor.evaluate(samples[index], target[selected], prediction[selected],
                                         state[selected], check=check)
    return visual, action, parity


def gradient_row(head, visual, action):
    """Measure gradients before wrapping in DDP. Reduce tensors first, then take norms."""
    shared = head.parent.shallow_out.weight
    params = [p for p in head.parameters() if p.requires_grad]
    gv, = torch.autograd.grad(visual, shared, retain_graph=True)
    gradients = torch.autograd.grad(action, params)
    if not torch.isfinite(torch.stack([g.float().norm() for g in gradients])).all():
        raise RuntimeError("Non-finite action gradient")
    grad_by_id = {id(p): g for p, g in zip(params, gradients, strict=True)}
    ga = grad_by_id[id(shared)]
    gain = grad_by_id[id(head.gain[-1].weight)]
    refiner = grad_by_id[id(head.parent.refiner.head.weight)]
    packed = torch.cat([v.detach().float().reshape(-1) for v in (gv, ga, gain, refiner, visual, action)])
    if dist.is_initialized():
        dist.all_reduce(packed)
        packed.div_(dist.get_world_size())
    if not torch.isfinite(packed).all():
        raise RuntimeError("Non-finite losses or reduced gradients")
    vg, ag, gg, rg, lv, la = packed.split([gv.numel(), ga.numel(), gain.numel(), refiner.numel(), 1, 1])
    nv, na = float(vg.norm()), float(ag.norm())
    valid = nv > 0 and na > 0
    return dict(visual_loss=float(lv), action_loss=float(la), visual_grad=nv, action_grad=na,
                gain_action_grad=float(gg.norm()), refiner_action_grad=float(rg.norm()),
                ratio=nv / na if valid else None,
                cosine=float(torch.dot(vg, ag) / (nv * na)) if valid else None)


def calibrate(rows):
    valid = [r for r in rows if r["ratio"] is not None]
    if not valid or len(valid) < 0.75 * len(rows):
        raise RuntimeError("Too few nonzero gradient pairs to calibrate the action term")
    for name in ("gain_action_grad", "refiner_action_grad"):
        if not any(r[name] > 0 for r in valid):
            raise RuntimeError(f"Missing action gradient: {name}")
    ratios = np.asarray([r["ratio"] for r in valid])
    cosines = np.asarray([r["cosine"] for r in valid])
    weight = TARGET_RATIO * float(np.median(ratios))
    if not math.isfinite(weight) or weight <= 0 or not np.isfinite(cosines).all():
        raise RuntimeError("Invalid gradient calibration")
    return dict(batches=len(rows), valid=len(valid), action_weight=weight, target_ratio=TARGET_RATIO,
                median_cosine=float(np.median(cosines)), negative_cosines=int((cosines < 0).sum()),
                weighted_ratio_p10_p50_p95=np.percentile(weight / ratios, [10, 50, 95]).tolist(),
                median_visual_grad=float(np.median([r["visual_grad"] for r in valid])),
                median_action_grad=float(np.median([r["action_grad"] for r in valid])))


def optimizer_for(head):
    groups = [dict(params=[p for p in module.parameters() if p.requires_grad], lr=peak, peak_lr=peak)
              for module, peak in ((head.parent, LR_OLD), (head.gain, LR_NEW))]
    return torch.optim.AdamW(groups, weight_decay=0.01)


def update(head, ema, optimizer, step, visual, action, weight, steps=PLAN_STEPS):
    for group in optimizer.param_groups:
        peak = group["peak_lr"]
        group["lr"] = learning_rate(step, steps, dict(lr=peak, final_lr=0.05 * peak, warmup_fraction=WARMUP_STEPS / steps))
    objective = visual + weight * action
    if not torch.isfinite(objective):
        raise RuntimeError("Non-finite V5 objective")
    objective.backward()
    trainable = [p for p in head.parameters() if p.requires_grad]
    if any((p.grad is not None) != p.requires_grad for p in head.parameters()):
        raise RuntimeError("Missing trainable gradients or unexpected frozen gradients")
    norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
    optimizer.step()
    decay = min(EMA_DECAY, (1.0 + step) / (10.0 + step))
    with torch.no_grad():
        for ep, p in zip(ema.parameters(), head.parameters(), strict=True):
            if p.requires_grad:
                ep.lerp_(p.detach(), 1.0 - decay)
    metrics = torch.stack([v.detach().float() for v in (visual, action, objective, norm)])
    if dist.is_initialized():
        dist.all_reduce(metrics)
        metrics.div_(dist.get_world_size())
    return dict(zip(("visual", "action", "objective", "grad_norm"), metrics.tolist(), strict=True))


def night_budget(seconds_per_step, hours=13.0):
    if not all(math.isfinite(n) and n > 0 for n in (seconds_per_step, hours)):
        raise ValueError("Expected positive finite timing and budget")
    evaluation, other = 6.5, 1.0
    choices = []
    for steps in (8280, 6900, 5520):
        train = steps * seconds_per_step / 3600
        total = train + evaluation + other
        choices.append(dict(steps=steps, train_hours=train, total_hours=total, fits=total <= hours))
    return dict(hours=hours, evaluation_hours=evaluation, overhead_hours=other, projections=choices,
                suggested_steps=next((item["steps"] for item in choices if item["fits"]), None))
