"""Run one closed loop at a time. Shadow actions never reach the simulator."""
from collections import defaultdict
import gc
import importlib
import os
import random
import sys
import traceback
from unittest.mock import patch

import numpy as np
import torch

from evaluation import run
from policy.inference import CAMERAS, FrozenPolicy, load_head
from . import WEIGHTS, completed, digest, location, require, write_json

OBJECTS = {
    "dump_bin_bigbin": ("deskbin", "dustbin"),
    "beat_block_hammer": ("hammer", "block"),
    "grab_roller": ("roller",),
    "place_empty_cup": ("cup", "coaster"),
    "place_object_stand": ("object", "displaystand"),
}


def rng():
    return random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state()


def restore(state):
    random.setstate(state[0])
    np.random.set_state(state[1])
    torch.set_rng_state(state[2])
    torch.cuda.set_rng_state(state[3])


@torch.inference_mode()
def predict(policy, heads, active, views, state, instruction):
    # FrozenPolicy.query still handles latent injection, normalization and action checks.
    features = policy.qwen(views, instruction)
    require(len(features) == 3 and policy.policy.seed == 0 and str(policy.policy.rand_device) == "cpu",
            "Expected dual Qwen and the archived FastWAM CPU noise seed 0")
    result = {}
    before = rng()
    after = None
    try:
        for v in (active, "V3" if active == "V2" else "V2"):
            if v != active:
                restore(before)
            head = heads[v]
            inputs = features if head.dual_shallow else features[:2]

            def capture(**kwargs):
                latent, logits = head(**kwargs, return_gate_logits=True)
                require(logits is not None and bool(logits.isfinite().all()), "Invalid gate")
                result["gate_" + v] = logits[0].float().sigmoid().cpu().numpy()
                return latent

            capture.dual_shallow = head.dual_shallow
            with patch.object(policy, "head", capture), patch.object(policy, "qwen", lambda *_: inputs):
                z, actions = policy.query(views.copy(), state.copy(), instruction)
            result["latent_" + v] = z[0, :, 0].float().cpu().numpy()
            result["action_" + v] = actions.copy()
            if v == active:
                after = rng()
    finally:
        restore(after if after is not None else before)
    return result


def snapshot(env, task, objects):
    robot = env.robot
    poses = [obj.get_pose() for obj in objects]
    data = dict(
        drive=robot.get_left_arm_jointState() + robot.get_right_arm_jointState(),
        qpos=robot.get_left_arm_real_jointState()[:-1] + robot.get_right_arm_real_jointState()[:-1],
        tcp=[robot.get_left_tcp_pose(), robot.get_right_tcp_pose()],
        objects=[np.r_[p.p, p.q] for p in poses],
        success=bool(env.eval_success),
    )
    if task == "beat_block_hammer":
        data["target_offset"] = (env.hammer.get_functional_point(0, "pose").p
                                 - env.block.get_functional_point(1, "pose").p)
        data["contact"] = env.check_actors_contact(env.hammer.get_name(), env.block.get_name())
    if task == "place_empty_cup":
        data["target_offset"] = (env.cup.get_functional_point(0, "pose").p
                                 - env.coaster.get_functional_point(0, "pose").p)
    if task == "place_object_stand":
        data["target_offset"] = poses[0].p - poses[1].p
    return data


def episode(env, config, policy, heads, case, active, repeat, folder, plan_id):
    task, row = case["task"], case["row"]
    old = case["archive"][active]
    limit = old["step_limit"]
    trace = defaultdict(list)
    expert = []
    attempt = run._expert_scene_attempt

    def observe_attempt(*args):
        expert.append(dict(solved=False))
        info, solved = attempt(*args)
        expert[-1].update(solved=solved, scene=info)
        return info, solved

    # Record the original reset helper's retries and arm-tag tolerance, never replace a seed.
    with patch.object(run, "_expert_scene_attempt", observe_attempt):
        run.prepare_policy_scene(env, row, config)
    try:
        env.set_instruction(instruction=row["instruction"])
        require(env.get_instruction() == row["instruction"] and env.step_lim == case["cap_full"]
                and env.take_action_cnt == 0 and not env.eval_success, "Unexpected initial condition")
        policy.policy.reset()
        names = list(OBJECTS[task])
        objects = [getattr(env, key) for key in names]
        if task == "dump_bin_bigbin":
            objects.extend(env.sphere_lst)
            names.extend(f"sphere_{i}" for i in range(len(env.sphere_lst)))

        def record():
            for key, value in snapshot(env, task, objects).items():
                trace[key].append(np.asarray(value).copy())

        record()
        while not env.eval_success and env.take_action_cnt < limit:
            step = int(env.take_action_cnt)
            if step % 24 == 0:
                obs = env.get_obs()
                views = np.stack([obs["observation"][k]["rgb"] for k in CAMERAS])
                state = np.asarray(obs["joint_action"]["vector"], dtype=np.float32)
                result = predict(policy, heads, active, views, state, row["instruction"])
                trace["step"].append(step)
                trace["rgb"].append(views)
                trace["state"].append(state.copy())
                for key, value in result.items():
                    trace[key].append(value)
            env.take_action(result["action_" + active][step % 24].copy(), action_type="qpos")
            require(env.take_action_cnt == step + 1, "Control counter stalled")
            record()
        success = bool(env.eval_success)
        require(success == bool(env.check_success()), "Native terminal predicate disagrees")
        controls = int(env.take_action_cnt)
    finally:
        env.close_env(clear_cache=True)

    arrays = {k: np.stack(v) for k, v in trace.items()}
    require(all(np.isfinite(a).all() for a in arrays.values()), "Non-finite telemetry")
    temp = folder / "trace.partial.npz"
    np.savez_compressed(temp, **arrays)
    temp.replace(folder / "trace.npz")
    meta = dict(task=task, seed=row["seed"], version=active, repeat=repeat, plan_id=plan_id,
                instruction=row["instruction"], head_sha256=old["head_sha256"], expert=expert,
                object_names=names, cameras=list(CAMERAS), step_limit=limit, controls=controls,
                success=success, short_win=success and controls <= case["cap_short"],
                chunks=len(trace["step"]), trace_sha256=digest(folder / "trace.npz"))
    write_json(folder / "done.json", meta)
    print(f"[DONE] {task}/{row['seed']} r{repeat} {active} success={success} controls={controls}", flush=True)


def worker(cfg, out, plan, plan_id, shard, repeats):
    todo = []
    for repeat in range(1, repeats + 1):
        for case in plan["cases"][shard::4]:
            order = list(WEIGHTS) if repeat % 2 else list(reversed(WEIGHTS))
            for v in order:
                folder = location(out, case, repeat, v)
                if not completed(folder, plan_id, case, repeat, v):
                    todo.append((case, v, repeat, folder))
    print(f"GPU {os.environ.get('CUDA_VISIBLE_DEVICES')} pending={len(todo)}", flush=True)
    if not todo:
        return
    root = cfg["paths"]["robotwin_root"]
    os.chdir(root)
    sys.path[:0] = [str(root), str(root / "script"), str(root / "description/utils")]
    classes = {t: getattr(importlib.import_module(f"envs.{t}"), t) for t in OBJECTS}
    weights = plan["weights"]
    prompts = [case["row"]["instruction"] for case, *_ in todo]
    failures = 0
    with FrozenPolicy(cfg, "MT-M1+", prompts, weights["V3"]) as policy:
        heads = dict(V2=load_head("MT-M1+", policy.device, weights["V2"]), V3=policy.head)
        for v, head in heads.items():
            require(head.shallow_gate and head.dual_shallow == (v == "V3") and
                    head.spatial_gate == (v == "V3"), f"Unexpected {v} architecture")
        for case, v, repeat, folder in todo:
            folder.mkdir(parents=True, exist_ok=True)
            print(f"[START] {folder}", flush=True)
            task = case["task"]
            try:
                episode(classes[task](), run.sim_config(root, task, "random"), policy, heads,
                        case, v, repeat, folder, plan_id)
            except Exception:
                failures += 1
                traceback.print_exc()
                write_json(folder / "error.json", dict(traceback=traceback.format_exc(), plan_id=plan_id))
                if failures >= 3:
                    raise RuntimeError("Stopping shard after three errors. Inspect worker log before resuming.")
            gc.collect()
    require(not failures, f"Shard {shard}: {failures} failed episodes")
