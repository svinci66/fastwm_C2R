"""Pinned V5 training plan, reproducible continuation and checkpoint checks."""
import json
import math
from pathlib import Path

import torch

from policy.inference import load_head
from policy.v5 import V3_SHA256, V5_CONFIG
from train_ddp import state_digest
from training.v5 import EMA_DECAY, LR_NEW, LR_OLD, OFFSET, PLAN_STEPS, SEED, WARMUP_STEPS, night_budget


def select_steps(seconds, hours):
    budget = night_budget(seconds, hours)
    if budget["suggested_steps"]:
        return budget["suggested_steps"]
    # Stay within the time target if all three standard lengths are too long.
    # 69 = 23 * 3 gives exact 25/75 exposure counts across 46 tasks and three equal stages.
    remaining = hours - budget["evaluation_hours"] - budget["overhead_hours"]
    steps = 69 * math.floor(remaining * 3600 / (69 * seconds))
    if steps <= WARMUP_STEPS:
        raise ValueError("No time left for V5 beyond the common warmup")
    return steps


def contract(parent, inputs, steps, weight, *, local=False):
    if not math.isfinite(weight) or weight <= 0:
        raise ValueError("Invalid action weight")
    if not local and (steps % 69 or not WARMUP_STEPS < steps <= PLAN_STEPS
                      or len(inputs["tasks"]) != 46 or not inputs["external_textures_sha256"]):
        raise ValueError("Invalid production V5 training plan")
    base = torch.load(parent, weights_only=True, map_location="cpu")["config"]
    keys = ("mode", "model_width", "num_blocks", "ff_widths", "refiner_channels", "refiner_layers",
            "shallow_gate", "shallow_dim", "spatial_gate", "dual_shallow")
    batch = 16 if local else 64
    return dict(**{k: base[k] for k in keys}, **V5_CONFIG, steps=steps, global_batch=batch,
                expected_tasks=len(inputs["tasks"]), tasks=inputs["tasks"], seed=SEED,
                exposures_per_task=steps * batch // len(inputs["tasks"]), aug_profile="v3",
                manifest_sha256=inputs["manifest_sha256"], external_textures_sha256=inputs["external_textures_sha256"],
                frozen_assets_sha256=inputs["features"], action_assets_sha256=inputs["action"],
                action_weight=weight, action_batch=batch // 16, action_horizon=32, action_executed=24,
                denoise_steps=10, action_noise_seed=0, action_beta=0.1, arm_weight=0.75, gripper_weight=0.25,
                warmup_steps=WARMUP_STEPS, lr_old=LR_OLD, lr_new=LR_NEW, final_lr_ratio=0.05,
                ema_decay=EMA_DECAY, weight_decay=0.01, grad_clip=1.0, gate_loss_weight=0.0,
                local_check=local, v5_recipe=1)


def permanent_steps(steps):
    if steps <= 0 or steps % 3:
        raise ValueError("Expected three equal stages")
    return (steps // 3, steps * 2 // 3, steps)


def step_path(out, step):
    return Path(out) / "checkpoints" / f"step_{step:06}.pt"


def latest_path(out, cfg):
    pointer = json.loads((out / "latest.json").read_text())
    step = pointer["step"]
    if type(step) is not int or not 0 < step <= cfg["steps"]:
        raise ValueError("Invalid checkpoint step")
    expected = step_path(out, step) if step in permanent_steps(cfg["steps"]) else out / "recovery.pt"
    if pointer["file"] != str(expected.relative_to(out)):
        raise ValueError("Unexpected V5 checkpoint path")
    return expected, step


def restore(out, cfg, head, ema, optimizer):
    path, pointer = latest_path(out, cfg)
    saved = torch.load(path, weights_only=True, map_location="cpu")
    step = saved["step"]
    # An interrupt after replacing recovery.pt but before replacing latest.json is recoverable.
    if (saved["config"] != cfg or not pointer <= step <= cfg["steps"]
            or (step != pointer and path.name != "recovery.pt")):
        raise ValueError("Checkpoint plan or step mismatch")
    head.load_state_dict(saved["raw_model"], strict=True)
    ema.load_state_dict(saved["model"], strict=True)
    optimizer.load_state_dict(saved["optimizer"])
    for group, peak in zip(optimizer.param_groups, (LR_OLD, LR_NEW), strict=True):
        if group["peak_lr"] != peak:
            raise ValueError("Incorrect optimizer group")
        for p in group["params"]:
            state = optimizer.state[p]
            if int(state["step"]) != step or not all(torch.isfinite(state[k]).all()
                                                     for k in ("exp_avg", "exp_avg_sq")):
                raise ValueError("Bad optimizer state")
    if not all(torch.isfinite(t).all() for m in (head, ema) for t in m.parameters()):
        raise ValueError("Non-finite checkpoint")
    return step


def read_plan(out):
    plan = json.loads((out / "plan.json").read_text())
    cfg = plan["config"]
    if (cfg["local_check"] or cfg["v5_parent_sha256"] != V3_SHA256 or cfg["v5_recipe"] != 1
            or cfg["global_batch"] != 64 or cfg["stream_offset"] != OFFSET
            or cfg["steps"] != select_steps(plan["seconds_per_step"], plan["hours"])
            or cfg["action_weight"] != plan["calibration"]["action_weight"]):
        raise ValueError("Invalid V5 plan")
    return cfg


def verify_final(out):
    cfg = read_plan(out)
    path, step = latest_path(out, cfg)
    if step != cfg["steps"] or path != step_path(out, step):
        raise ValueError("V5 training incomplete")
    if set((out/"checkpoints").glob("*.pt")) != {step_path(out, i) for i in permanent_steps(step)}:
        raise ValueError("Expected exactly three V5 checkpoints")
    payload = torch.load(path, weights_only=True, map_location="cpu")
    if (payload["config"] != cfg or payload["step"] != step or not cfg["ema_decay"]
            or "raw_model" not in payload or "optimizer" not in payload):
        raise ValueError("Invalid final V5 EMA")
    head = load_head("MT-M1+", "cpu", path)
    if not head.requires_state or not all(torch.isfinite(t).all() for t in head.parameters()):
        raise ValueError("Bad final V5 model")
    if state_digest(head) != json.loads((out / "completed.json").read_text())["ema_sha256"]:
        raise ValueError("Final EMA differs from the verified DDP state")
    return path
