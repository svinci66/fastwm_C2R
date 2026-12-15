"""Run V3 closed-loop, routing at most one query to the live V2 predictions."""

from collections import defaultdict
import gc
import importlib
import os
import sys
import traceback
from unittest.mock import patch

import numpy as np

from evaluation import run
from evaluation.phase2.rollout import OBJECTS, predict, snapshot
from policy.inference import CAMERAS, FrozenPolicy, load_head
from . import BIN, digest, finished, folder, require, variants, write_json


def route(prediction, step, name, scheduled):
    # V3 remains first in predict() even on an intervention. Only the action selector changes.
    if step not in scheduled:
        return prediction["action_V3"], 0
    source = "V3" if name == "sham" else "V2"
    return prediction["action_" + source].copy(), 3 if source == "V3" else 2


def episode(env, config, policy, heads, case, name, path, plan_id):
    task, row = case["task"], case["row"]
    scheduled = variants(case)[name]
    trace = defaultdict(list)
    expert = []
    attempt = run._expert_scene_attempt

    def observe(*args):
        expert.append(dict(solved=False))
        info, solved = attempt(*args)
        expert[-1].update(solved=solved, scene=info)
        return info, solved

    with patch.object(run, "_expert_scene_attempt", observe):
        run.prepare_policy_scene(env, row, config)
    try:
        env.set_instruction(instruction=row["instruction"])
        require(
            env.get_instruction() == row["instruction"]
            and env.step_lim == case["cap_full"]
            and env.take_action_cnt == 0
            and not env.eval_success,
            "Unexpected reset",
        )
        policy.policy.reset()
        names = list(OBJECTS[task])
        objects = [getattr(env, k) for k in names]
        if task == BIN:
            require(len(env.sphere_lst) == 5, "Unexpected ball count")
            objects.extend(env.sphere_lst)
            names.extend(f"sphere_{i}" for i in range(len(env.sphere_lst)))

        def record():
            for k, x in snapshot(env, task, objects).items():
                trace[k].append(np.asarray(x).copy())

        record()
        while not env.eval_success and env.take_action_cnt < case["cap_full"]:
            s = int(env.take_action_cnt)
            if s % 24 == 0:
                obs = env.get_obs()
                views = np.stack([obs["observation"][k]["rgb"] for k in CAMERAS])
                state = np.asarray(obs["joint_action"]["vector"], dtype=np.float32)
                pred = predict(policy, heads, "V3", views, state, row["instruction"])
                chunk, code = route(pred, s, name, scheduled)
                trace["step"].append(s)
                trace["route"].append(code)
                trace["rgb"].append(views)
                trace["state"].append(state.copy())
                for v in heads:
                    trace["action_" + v].append(pred["action_" + v])
            action = chunk[s % 24].copy()
            trace["executed"].append(action.copy())
            env.take_action(action, action_type="qpos")
            require(env.take_action_cnt == s + 1, "Control counter stalled")
            record()
        win, n = bool(env.eval_success), int(env.take_action_cnt)
        require(win == bool(env.check_success()), "Terminal predicate changed")
    finally:
        env.close_env(clear_cache=True)

    arrays = {k: np.stack(x) for k, x in trace.items()}
    require(all(np.isfinite(x).all() for x in arrays.values()), "Nonfinite trace")
    temp = path / "trace.partial.npz"
    np.savez_compressed(temp, **arrays)
    temp.replace(path / "trace.npz")
    write_json(
        path / "done.json",
        dict(
            plan_id=plan_id,
            task=task,
            seed=row["seed"],
            variant=name,
            steps=scheduled,
            cap=case["cap_full"],
            controls=n,
            success=win,
            short_win=win and n <= case["cap_short"],
            expert=expert,
            object_names=names,
            trace_sha256=digest(path / "trace.npz"),
        ),
    )
    print(f"[DONE] {path} controls={n} success={win}", flush=True)


def worker(cfg, out, plan, plan_id, shard):
    todo = [
        (c, name, folder(out, c, name))
        for c in plan["cases"]
        if c["shard"] == shard
        for name in variants(c)
        if not finished(folder(out, c, name), plan_id, c, name)
    ]
    print(f"shard={shard} pending={len(todo)}", flush=True)
    if not todo:
        return
    root = cfg["paths"]["robotwin_root"]
    os.chdir(root)
    sys.path[:0] = [str(root), str(root / "script"), str(root / "description/utils")]
    classes = {t: getattr(importlib.import_module(f"envs.{t}"), t) for t in OBJECTS}
    prompts = [c["row"]["instruction"] for c, _, _ in todo]
    weights = plan["weights"]
    errors = 0
    with FrozenPolicy(cfg, "MT-M1+", prompts, weights["V3"]) as policy:
        heads = dict(V2=load_head("MT-M1+", policy.device, weights["V2"]), V3=policy.head)
        for v, head in heads.items():
            require(
                head.shallow_gate and head.dual_shallow == (v == "V3") and head.spatial_gate == (v == "V3"),
                f"Unexpected head {v}",
            )
        # Two Phase 2 first episodes had different initial frames. Warm reset, never scored.
        first = todo[0][0]
        task = first["task"]
        env = classes[task]()
        print(f"[WARMUP] {task}/{first['seed']} reset only", flush=True)
        run.prepare_policy_scene(env, first["row"], run.sim_config(root, task, "random"))
        try:
            env.get_obs()
        finally:
            env.close_env(clear_cache=True)
        del env
        gc.collect()
        for case, name, path in todo:
            path.mkdir(parents=True, exist_ok=True)
            print(f"[START] {path}", flush=True)
            task = case["task"]
            try:
                episode(
                    classes[task](), run.sim_config(root, task, "random"), policy, heads, case, name, path, plan_id
                )
            except Exception:
                errors += 1
                traceback.print_exc()
                write_json(path / "error.json", dict(plan_id=plan_id, traceback=traceback.format_exc()))
                if errors >= 3:
                    raise RuntimeError("Three failed episodes on this shard")
            gc.collect()
    require(errors == 0, f"{errors} failed episodes on shard {shard}")
