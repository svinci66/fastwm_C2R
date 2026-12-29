"""Clean rollouts with either V3 alone or two explicitly paired visual paths."""
import contextlib
import gc
import hashlib
import importlib
import io
import json
import os
from pathlib import Path
import random
import sys
import tempfile
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
KIT = HERE.parents[1] / "vlm_wam_50task_kit"
sys.path[:0] = [str(KIT), str(HERE.parent)]
from d1.patch_evaluator import first_observation as base_observation
from evaluation import run
from kit_config import load_config
from policy.encoders import validate_rgb
from policy.inference import CAMERAS, FrozenPolicy
from training.features import digest_object

START = 100000
MODES = ("native", "v3")
CONTROL = dict(seed=0, rand_device="cpu", action_horizon=32, replan_steps=24, num_inference_steps=10)


def read(path):
    # A newly replaced file on the shared volume can briefly appear empty.
    for delay in (0.2, 0.8, 2.0, None):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError, FileNotFoundError):
            if delay is None:
                raise
            time.sleep(delay)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     prefix=f".{path.name}.", delete=False) as stream:
        tmp = Path(stream.name)
        try:
            json.dump(data, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def seal(path, data):
    write_json(path, dict(data=data, sha256=digest_object(data)))


def unseal(path):
    rec = read(path)
    if rec["sha256"] != digest_object(rec["data"]):
        raise ValueError(f"Checksum mismatch: {path}")
    return rec["data"]


def clean_config(root, task):
    cfg = run.sim_config(root, task, "clean")
    dr = cfg["domain_randomization"]
    if (cfg["task_config"] != "demo_clean" or dr.get("clean_background_rate") != 1
            or any(v for k, v in dr.items() if k != "clean_background_rate")):
        raise ValueError(f"Expected original demo_clean settings, found {dr}")
    return cfg


def prompt(generator, task, scene, seed):
    # FastWAM's released policy uses unseen language in both visual domains.
    pool = generator(task, [scene], 100, seed=seed)[0]["unseen"]
    text = random.Random(f"{seed}:select").choice(pool)
    if not text.strip() or "{" in text or "}" in text:
        raise ValueError(f"Invalid prompt {text!r}")
    return text


def panel_for(out, task, plan_id):
    path = out / "panel" / f"{task}.json"
    if not path.exists():
        if any(any((out / folder / task).glob("*.json")) for folder in ("pairs", "episodes")):
            raise ValueError(f"Missing panel for existing results: {task}")
        return dict(task=task, plan=plan_id, accepted=[], rejected=[], next_seed=START)
    p = unseal(path)
    seeds = [r["seed"] for r in p["accepted"]]
    if (p["plan"] != plan_id or p["task"] != task or len(seeds) > 20 or seeds != sorted(seeds)
            or sorted(seeds + [r["seed"] for r in p["rejected"]]) != list(range(START, p["next_seed"]))
            or any(r["episode"] != i or not r["instruction"].strip() for i, r in enumerate(p["accepted"]))):
        raise ValueError(f"Invalid Clean panel: {path}")
    return p


def screen(out, p, count, env, cfg, generator):
    """The expert alone accepts the next seed. Persist choices before either policy is run."""
    from envs.utils.create_actor import UnStableError
    task = p["task"]
    while len(p["accepted"]) < count:
        index, seed = len(p["accepted"]), p["next_seed"]
        if seed >= START + 10000:
            raise RuntimeError(f"Screening exhausted for {task}")
        scene, reason = None, "expert_failed"
        try:
            scene = run.expert_scene(env, index, seed, cfg)
        except (UnStableError, IndexError, KeyError, TypeError) as exc:
            reason = f"{type(exc).__name__}: {exc}"
        except AssertionError as exc:
            if str(exc) != "target_pose cannot be None for move action.":
                raise
            reason = str(exc)
        if scene is None:
            p["rejected"].append(dict(seed=seed, reason=reason))
        else:
            p["accepted"].append(dict(episode=index, seed=seed, scene=scene,
                                      instruction=prompt(generator, task, scene, seed)))
        p["next_seed"] += 1
        seal(out / "panel" / f"{task}.json", p)
        print(f"[screen] {task} seed={seed} accepted={len(p['accepted'])}/{count}", flush=True)


def first_observation(env, views, vector):
    data = base_observation(env, views, vector)
    # SAPIEN's get_all_actors omits articulated objects such as the laptop.
    joints = []
    for obj in env.scene.get_all_articulations():
        pose = obj.get_root_pose()
        joints.append((obj.get_name(), pose.p.tolist(), pose.q.tolist(), obj.get_qpos().tolist()))
    data["articulations_sha256"] = digest_object(sorted(joints))
    return data


def valid_initial(initial):
    for k in ("actors_sha256", "rgb_sha256", "articulations_sha256"):
        if len(bytes.fromhex(initial[k])) != 32:
            raise ValueError(f"Invalid {k}")
    if (initial["clutter"] or len(initial["state"]) != 14 or not np.isfinite(initial["state"]).all()
            or "table_xy" not in initial or "table_z" not in initial):
        raise ValueError("Invalid Clean initial observation")


def observe(env):
    obs = env.get_obs()
    views = np.stack([obs["observation"][k]["rgb"] for k in CAMERAS])
    validate_rgb(views)
    state = np.asarray(obs["joint_action"]["vector"], dtype=np.float32)
    if state.shape != (14,) or not np.isfinite(state).all():
        raise ValueError("Invalid joint state")
    return obs, views, state


@torch.inference_mode()
def actions_for(policy, mode, observation, text):
    obs, views, state = observation
    if mode == "native":
        # No visual hook is installed. Use the released image preprocessing and Wan VAE.
        actions = policy.policy._infer_action_chunk(obs, text)
    elif mode == "v3":
        _, actions = policy.query(views, state, text)
    else:
        raise ValueError(mode)
    if actions.shape != (32, 14) or actions.dtype != np.float32 or not np.isfinite(actions).all():
        raise ValueError("Invalid FastWAM chunk")
    return actions


class ResetError(RuntimeError):
    """A registered seed still needs a fresh process. It has no policy verdict."""


def reset(env, cfg, row, limit, match, *, v3_only=False):
    from envs.utils.create_actor import UnStableError
    for attempt in range(1, 6):
        # play_once populates task state used by check_success. The same RoboTwin
        # instance must then be set up again for the policy.
        try:
            if v3_only:
                # screen() already required a successful expert. Keep the scene metadata
                # even if replaying that expert trajectory is nondeterministic.
                info, solved = run._expert_scene_attempt(env, row["episode"], row["seed"], cfg)
            else:
                info = run.expert_scene(env, row["episode"], row["seed"], cfg)
                solved = info is not None
        except (UnStableError, AssertionError, IndexError, KeyError, TypeError) as exc:
            print(f"[reset] expert {attempt}/5 {exc}", flush=True)
            continue
        if info is None or info != row["scene"]:
            print(f"[reset] expert {attempt}/5 seed={row['seed']} missing or changed scene: {info}", flush=True)
            continue
        if not solved:
            print(f"[reset] expert {attempt}/5 seed={row['seed']} unsolved, scene metadata matched", flush=True)
            if attempt < 5 or not v3_only or not info or match is not None:
                continue
            # Like evaluation.run.prepare_policy_scene, require play_once to finish
            # on this attempt. Here we also require identical arm tags, not just objects.
            print(f"[reset] keeping screened seed={row['seed']} and original instruction", flush=True)
        keep = False
        try:
            run.setup(env, row["episode"], row["seed"], cfg)
            if env.step_lim != limit or env.take_action_cnt or env.eval_success:
                raise ValueError("Incorrect initial step count, step limit or verdict")
            env.set_instruction(instruction=row["instruction"])
            obs = observe(env)
            initial = first_observation(env, obs[1], obs[2])
            valid_initial(initial)
            if match is not None and initial != match:
                diff = [k for k in initial if initial[k] != match.get(k)]
                print(f"[reset] initial mismatch {attempt}/5 {diff}", flush=True)
                continue
            keep = True
            return env, obs, initial, attempt, solved
        except UnStableError as exc:
            print(f"[reset] unstable {attempt}/5 {exc}", flush=True)
        finally:
            if not keep:
                env.close_env(clear_cache=True)
    raise ResetError(f"Failed to reproduce {cfg['task_name']} seed={row['seed']}. No substitution.")


def rollout(policy, mode, env, cfg, row, limit, match, *, v3_only=False):
    env, obs, initial, attempts, solved = reset(env, cfg, row, limit, match, v3_only=v3_only)
    try:
        policy.policy.reset()
        chunks = 0
        while not env.eval_success and env.take_action_cnt < limit:
            step = int(env.take_action_cnt)
            if step % 24 == 0:
                actions = actions_for(policy, mode, observe(env) if step else obs, row["instruction"])
                if step == 0:
                    first_chunk = hashlib.sha256(actions.tobytes()).hexdigest()
                chunks += 1
            with contextlib.redirect_stdout(io.StringIO()):
                env.take_action(actions[step % 24].copy(), action_type="qpos")
            if env.take_action_cnt != step + 1:
                raise RuntimeError("Unexpected simulator control count")
        if bool(env.eval_success) != bool(env.check_success()):
            raise RuntimeError("Inconsistent terminal verdict")
        return dict(initial=initial, success=bool(env.eval_success), controls=int(env.take_action_cnt),
                    chunks=chunks, attempts=attempts, expert_replay_solved=solved, first_chunk_sha256=first_chunk)
    finally:
        env.close_env(clear_cache=True)


def metadata(p, row, limit, v3_only=False):
    order = ("v3",) if v3_only else (MODES if row["episode"] % 2 == 0 else MODES[::-1])
    return dict(task=p["task"], plan=p["plan"], domain="demo_clean", instruction_type="unseen",
                row=row, step_limit=limit, order=list(order))


def flatten(record, meta):
    if record["metadata"] != meta:
        raise ValueError("Episode metadata differs from panel")
    row = meta["row"]
    limit = meta["step_limit"]
    flat = dict(task=meta["task"], episode=row["episode"], seed=row["seed"],
                instruction=row["instruction"], step_limit=limit)
    modes = ("v3",) if meta["order"] == ["v3"] else MODES
    if ("native" in record) != ("native" in modes):
        raise ValueError("Unexpected policy set")
    if "native" in modes and record["native"]["initial"] != record["v3"]["initial"]:
        raise ValueError("Different initial conditions")
    valid_initial(record["v3"]["initial"])
    flat["initial_sha256"] = digest_object(record["v3"]["initial"])
    for mode in modes:
        r = record[mode]
        n = r["controls"]
        if (type(r["success"]) is not bool or type(n) is not int or not 0 < n <= limit
                or (not r["success"] and n != limit) or r["chunks"] != (n + 23) // 24
                or not 1 <= r["attempts"] <= 5 or len(bytes.fromhex(r["first_chunk_sha256"])) != 32):
            raise ValueError(f"Invalid {mode} episode")
        flat[mode], flat[mode + "_steps"] = r["success"], n
        if modes == ("v3",):
            # Records from 6ee2f22 were only written after successful expert replay.
            solved = r.get("expert_replay_solved", True)
            if type(solved) is not bool or (not solved and r["attempts"] != 5):
                raise ValueError("Invalid V3 expert replay status")
            flat["expert_replay_solved"] = solved
    return flat


def pair_path(out, task, row, v3_only=False):
    return out / ("episodes" if v3_only else "pairs") / task / f"{row['seed']}.json"


def collect(out, p, count, limit, repair=False, *, v3_only=False):
    rows, todo = [], []
    for row in p["accepted"][:count]:
        path = pair_path(out, p["task"], row, v3_only)
        if path.exists():
            try:
                rows.append(flatten(unseal(path), metadata(p, row, limit, v3_only)))
                continue
            except (KeyError, TypeError, ValueError, OverflowError) as exc:
                if not repair:
                    raise
                backup = path.with_suffix(f".stale.{time.time_ns()}")
                path.rename(backup)
                print(f"[repair] {backup} ({exc})", flush=True)
        todo.append(row)
    return rows, todo


def worker(out, checkpoint, plan, task, count):
    v3_only = plan["v3_only"]
    if type(v3_only) is not bool:
        raise ValueError("Invalid Clean evaluation mode")
    cfg = load_config()
    root = cfg["paths"]["robotwin_root"]
    os.chdir(root)
    sys.path[:0] = [str(root), str(root / "script"), str(root / "description/utils")]
    # One task per process. Reuse its cuRobo planner across complete scene resets.
    env = getattr(importlib.import_module(f"envs.{task}"), task)()
    config = clean_config(root, task)
    generator, language = run.load_language(cfg["paths"]["description_root"])
    if language != plan["language"]:
        raise ValueError("Language changed")
    limit = plan["limits"][task]
    p = panel_for(out, task, digest_object(plan))
    screen(out, p, count, env, config, generator)
    gc.collect()
    todo = collect(out, p, count, limit, repair=True, v3_only=v3_only)[1]
    if not todo:
        return
    deferred = []
    with FrozenPolicy(cfg, "MT-M1+", [r["instruction"] for r in todo], checkpoint) as policy:
        if any(getattr(policy.policy, k) != v for k, v in CONTROL.items()) or policy.qwen is None:
            raise ValueError("Unexpected policy settings")
        for row in todo:
            meta = metadata(p, row, limit, v3_only)
            result = dict(metadata=meta, gpu=torch.cuda.get_device_name())
            match = None
            try:
                for mode in meta["order"]:
                    result[mode] = rollout(policy, mode, env, config, row, limit, match, v3_only=v3_only)
                    match = result[mode]["initial"]
                    gc.collect()
            except ResetError as exc:
                if not v3_only:
                    raise
                deferred.append(row["seed"])
                print(f"[reset] deferred: {exc}", flush=True)
                continue
            flat = flatten(result, meta)
            seal(pair_path(out, task, row, v3_only), result)
            verdicts = " ".join(f"{m}={flat[m]}" for m in meta["order"])
            print(f"[clean] {task} {row['seed']} {verdicts}", flush=True)
    if deferred:
        raise ResetError(f"{task} needs a fresh process for registered seeds {deferred}")


if __name__ == "__main__":
    out = Path(sys.argv[1]).resolve()
    # Use the validated parent plan directly, never a second read from a different mount.
    plan = json.load(sys.stdin)
    worker(out, Path(plan["checkpoint"]), plan, sys.argv[2], int(sys.argv[3]))
