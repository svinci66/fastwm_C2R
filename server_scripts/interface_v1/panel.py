"""Preregister both domains and replay each physical start under a bounded reset budget."""
import contextlib
import gc
import hashlib
import importlib
import io
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import torch

from clean_pair.paired import CONTROL, observe, prompt, read, seal, unseal
from evaluation import run
from evaluation.v6b import FASTWAM_SHA256, V3_SHA256
from kit_config import load_config
from policy.encoders import validate_rgb
from policy.inference import CAMERAS
from training.features import digest_object

START = 730000
MAX_RESETS = 5
DOMAINS = ("clean", "random")
GROUPS = (["N", "A"], ["L", "Rz", "Rp"])
NOISE = hashlib.sha256(torch.randn((1, 32, 14), device="cpu", dtype=torch.float32,
                                   generator=torch.Generator(device="cpu").manual_seed(0)).numpy().tobytes()).hexdigest()


def _digest(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _rgb(views):
    validate_rgb(views)
    return dict(rgb_sha256=hashlib.sha256(views.tobytes()).hexdigest(),
                camera_sha256={k: hashlib.sha256(x.tobytes()).hexdigest() for k, x in zip(CAMERAS, views)})


def fixed_clutter_bounds(env):
    # RoboTwin adds the table offset to mutable default lists. Starting every
    # setup from fresh copies avoids dependence on retries and previous episodes.
    original = env.get_cluttered_table
    _, x, y, z = original.__defaults__
    if [x, y, z] != [[-0.59, 0.59], [-0.34, 0.34], [0.741]]:
        raise ValueError("Unexpected or already mutated RoboTwin clutter bounds")
    env.interface_bounds = None

    def place():
        bounds = [list(x), list(y), list(z)]
        env.interface_bounds = bounds
        return original(xlim=bounds[0], ylim=bounds[1], zlim=bounds[2])

    env.get_cluttered_table = place


def fingerprint(env, views, state):
    actors, joints = [], []
    for obj in env.scene.get_all_actors():
        pose = obj.get_pose()
        actors.append([obj.get_name(), pose.p.tolist(), pose.q.tolist()])
    for obj in env.scene.get_all_articulations():
        pose = obj.get_root_pose()
        joints.append([obj.get_name(), pose.p.tolist(), pose.q.tolist(), obj.get_qpos().tolist()])
    actors.sort()
    joints.sort()
    return dict(**_rgb(views), state=state.tolist(), actors=actors, articulations=joints,
                actors_sha256=digest_object(actors), articulations_sha256=digest_object(joints),
                bounds=env.interface_bounds, table_xy=np.asarray(env.table_xy_bias, dtype=float).tolist(),
                table_z=float(env.table_z_bias), table_height=0.74 + float(env.table_z_bias),
                textures=[env.wall_texture, env.table_texture],
                clutter=[[str(o["object_type"]), str(o["object_index"])] for o in env.record_cluttered_objects])


def _valid_initial(initial, domain):
    if (not _digest(initial["rgb_sha256"]) or set(initial["camera_sha256"]) != set(CAMERAS)
            or not all(map(_digest, initial["camera_sha256"].values()))
            or np.shape(initial["state"]) != (14,) or np.shape(initial["table_xy"]) != (2,)
            or not np.isfinite(initial["state"] + initial["table_xy"] + [initial["table_z"]]).all()
            or initial["table_height"] != 0.74 + initial["table_z"] or len(initial["textures"]) != 2
            or not isinstance(initial["clutter"], list) or (domain == "clean" and initial["clutter"])
            or (domain == "random" and not initial["bounds"])):
        raise ValueError(f"Invalid {domain} initial observation")
    for key, width in [("actors", 3), ("articulations", 4)]:
        objects = initial[key]
        if (not objects or initial[key + "_sha256"] != digest_object(objects)
                or any(len(o) != width or len(o[1]) != 3 or len(o[2]) != 4
                       or not all(np.isfinite(x).all() for x in o[1:]) for o in objects)):
            raise ValueError(f"Invalid {key}")


def _path(out, domain, task):
    return out / "panel" / domain / f"{task}.json"


def _lock(out):
    return out / "panel" / "lock.json"


def _registration_failures(row, low, high):
    failures = row.get("registration_failures", [])
    if (not isinstance(failures, list) or not low <= len(failures) <= high
            or any(not isinstance(s, str) or not s for s in failures)):
        raise ValueError("Invalid registration reset log")


def panel_for(out, plan, domain, task):
    if domain not in DOMAINS or task not in plan["tasks"] or plan["size"] not in (1, 20):
        raise ValueError("Unknown task, domain or panel size")
    path = _path(out, domain, task)
    identity = dict(task=task, domain=domain, task_config=run.DOMAINS[domain], plan=digest_object(plan),
                    step_limit=plan["limits"][task], instruction_type="unseen", start_seed=START)
    locked = _lock(out).exists()
    if not locked and (out / "results").exists() and any((out / "results").glob("*/*/*/*.json")):
        raise ValueError("Results without a registered panel lock")
    if not path.exists() and not locked:
        return dict(**identity, next_seed=START, accepted=[], rejected=[])
    p = unseal(path)
    accepted, rejected = p["accepted"], p["rejected"]
    seeds = [r["seed"] for r in accepted]
    skipped = [r["seed"] for r in rejected]
    exclusions = set(plan["excluded"].get(task, []))
    if (any(p[k] != v for k, v in identity.items()) or len(seeds) > plan["size"]
            or type(p["next_seed"]) is not int or not START <= p["next_seed"] <= START + 10000
            or any(type(x) is not int for x in seeds + skipped)
            or sorted(seeds + skipped) != list(range(START, p["next_seed"]))
            or seeds != sorted(seeds) or skipped != sorted(skipped) or exclusions.intersection(seeds)
            or any(not r["reason"] or (r["reason"] == "excluded") != (r["seed"] in exclusions) for r in rejected)
            or any(r["episode"] != i or not isinstance(r["scene"], dict) or not r["instruction"].strip()
                   for i, r in enumerate(accepted))):
        raise ValueError(f"Inconsistent candidate ledger: {path}")
    for row in accepted:
        _registration_failures(row, 0, MAX_RESETS - 1)
        _valid_initial(row["initial"], domain)
    for row in rejected:
        n = MAX_RESETS if row["reason"] == "registration_reset_exhausted" else 0
        _registration_failures(row, n, n)
    if "registering" in p:
        row = p["registering"]
        if (locked or len(accepted) == plan["size"] or row["episode"] != len(accepted)
                or row["seed"] != p["next_seed"] or row["seed"] in exclusions or "initial" in row
                or not isinstance(row["scene"], dict) or not row["instruction"].strip()):
            raise ValueError(f"Inconsistent pending registration: {path}")
        _registration_failures(row, 1, MAX_RESETS)
    if locked:
        lock = unseal(_lock(out))
        if (lock["plan"] != p["plan"] or len(seeds) != plan["size"]
                or set(lock["panels"]) != {f"{d}/{t}" for d in DOMAINS for t in plan["tasks"]}
                or lock["panels"][f"{domain}/{task}"] != digest_object(p)):
            raise ValueError(f"Registered panel changed: {path}")
    return p


def _obs_path(out, domain, task, episode):
    return out / "observations" / domain / task / f"{episode}.npz"


def _store_sample(path, views, state, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            np.savez(f, views=views, state=state, instruction=text)
            f.flush()
            os.fsync(f.fileno())
            f.close()
            if path.exists():  # orphan left by interruption just before sealing panel
                path.rename(path.with_suffix(f".orphan.{time.time_ns()}"))
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def _sample(out, domain, task, row):
    path = _obs_path(out, domain, task, row["episode"])
    with np.load(path, allow_pickle=False) as sample:
        views, state, text = sample["views"], sample["state"], str(sample["instruction"].item())
    initial = row["initial"]
    if (any(initial[k] != v for k, v in _rgb(views).items()) or state.dtype != np.float32
            or state.tolist() != initial["state"] or text != row["instruction"]):
        raise ValueError(f"Observation changed: {path}")
    return views, state, text


def observation(out, plan, domain, task, episode):
    if not _lock(out).is_file() or not 0 <= episode < min(2, plan["size"]):
        raise ValueError("Use the registered timing observations only")
    return _sample(out, domain, task, panel_for(out, plan, domain, task)["accepted"][episode])


def lock_panel(out, plan):
    """Global barrier. Only a complete pair of panels can authorize policy calls."""
    panels = {}
    generator, lang = run.load_language(load_config()["paths"]["description_root"])
    if lang != plan["language"] or not lang["commit"]:
        raise ValueError("Official language changed")
    for domain in DOMAINS:
        for task in plan["tasks"]:
            p = panel_for(out, plan, domain, task)
            if len(p["accepted"]) != plan["size"]:
                raise ValueError(f"Incomplete registration: {domain}/{task}")
            for row in p["accepted"]:
                if prompt(generator, task, row["scene"], row["seed"]) != row["instruction"]:
                    raise ValueError(f"Official unseen text differs: {domain}/{task}")
                if row["episode"] < 2:
                    _sample(out, domain, task, row)
            panels[f"{domain}/{task}"] = digest_object(p)
    value = dict(plan=digest_object(plan), panels=panels)
    if not _lock(out).exists():
        seal(_lock(out), value)
    if unseal(_lock(out)) != value:
        raise ValueError("Changed global panel lock")
    return digest_object(value)


def _initial(env, cfg, row, limit):
    run.setup(env, row["episode"], row["seed"], cfg)
    if env.step_lim != limit or env.take_action_cnt != 0 or env.eval_success:
        raise ValueError("Invalid original horizon or initial verdict")
    env.set_instruction(instruction=row["instruction"])
    observation = observe(env)
    initial = fingerprint(env, observation[1], observation[2])
    _valid_initial(initial, "clean" if cfg["task_config"] == "demo_clean" else "random")
    return observation, initial


def _expert(env, episode, seed, cfg, unstable):
    # Keep the observed RoboTwin planning failures scoped to the expert call.
    # Never convert arbitrary configuration, observation or policy errors to missing data.
    try:
        scene = run.expert_scene(env, episode, seed, cfg)
    except unstable as exc:
        return None, f"{type(exc).__name__}: {exc}"
    except (AssertionError, IndexError, TypeError) as exc:
        known = {AssertionError: "target_pose cannot be None for move action.",
                 IndexError: "list index out of range",
                 TypeError: "'NoneType' object is not subscriptable"}
        if str(exc) != known.get(type(exc)):
            raise
        return None, f"{type(exc).__name__}: {exc}"
    return scene, "expert_failed" if scene is None else ""


def _register_initial(out, p, row, env, cfg, unstable):
    # The first expert has just succeeded. After an unstable setup or a crash,
    # restore the same expert history before trying the policy-side setup again.
    domain, task, seed = p["domain"], p["task"], row["seed"]
    path = _path(out, domain, task)
    failures = row["registration_failures"]
    while len(failures) < MAX_RESETS:
        replay = bool(failures)
        failures.append("interrupted during registration")
        seal(path, p)
        if replay:
            scene, reason = _expert(env, row["episode"], seed, cfg, unstable)
            if scene != row["scene"]:
                failures[-1] = reason or f"expert replay scene mismatch: {scene}"
                continue
        try:
            try:
                (_, views, state), initial = _initial(env, cfg, row, p["step_limit"])
            except unstable as exc:
                failures[-1] = f"unstable setup: {exc}"
                continue
            if row["episode"] < 2:
                _store_sample(_obs_path(out, domain, task, row["episode"]), views, state, row["instruction"])
        finally:
            env.close_env(clear_cache=True)
        failures.pop()
        row["initial"] = initial
        return True
    return False


def screen(out, plan, p, env, cfg, generator):
    from envs.utils.create_actor import UnStableError
    domain, task = p["domain"], p["task"]
    excluded = set(plan["excluded"].get(task, []))
    while len(p["accepted"]) < plan["size"]:
        i, seed = len(p["accepted"]), p["next_seed"]
        if seed >= START + 10000:
            raise RuntimeError(f"Screening exhausted for {domain}/{task}")
        row = p.get("registering")
        reason = "excluded"
        if row is None and seed not in excluded:
            scene, reason = _expert(env, i, seed, cfg, UnStableError)
            if scene is not None:
                row = p["registering"] = dict(seed=seed, episode=i, scene=scene, registration_failures=[],
                                              instruction=prompt(generator, task, scene, seed))
        if row is None:
            p["rejected"].append(dict(seed=seed, reason=reason))
        else:
            ready = _register_initial(out, p, row, env, cfg, UnStableError)
            del p["registering"]
            if ready:
                p["accepted"].append(row)
            else:
                p["rejected"].append(dict(**row, reason="registration_reset_exhausted"))
            if row["registration_failures"]:
                print(f"[registration] {domain}/{task} seed={seed} accepted={ready} "
                      f"failures={row['registration_failures']}", flush=True)
        p["next_seed"] += 1
        seal(_path(out, domain, task), p)
        print(f"[screen] {domain}/{task} seed={seed} accepted={len(p['accepted'])}/{plan['size']}", flush=True)


def order(arm, episode):
    group = next(g for g in GROUPS if arm in g)
    offset = episode % len(group)
    return group[offset:] + group[:offset]


def _weights(out, plan, arms):
    result = {"N": plan.get("fastwam_sha256", FASTWAM_SHA256), "A": plan.get("v3_sha256", V3_SHA256)}
    if result != {"N": FASTWAM_SHA256, "A": V3_SHA256}:
        raise ValueError("Wrong N or A weights")
    for arm in arms:
        if arm not in GROUPS[0]:
            if arm not in GROUPS[1]:
                raise ValueError(arm)
            path = out / "weights" / f"{arm}.json"
            if not path.is_file():
                result[arm] = None
            else:
                result[arm] = read(path)["sha256"]
                if not _digest(result[arm]):
                    raise ValueError(f"Invalid weight digest: {arm}")
    return result


def _key(p, row, arm, weights):
    return dict(task=p["task"], domain=p["domain"], arm=arm, seed=row["seed"], episode=row["episode"],
                instruction=row["instruction"], step_limit=p["step_limit"], initial_sha256=digest_object(row["initial"]),
                scene_sha256=digest_object(row["scene"]), order=order(arm, row["episode"]),
                plan=p["plan"], weight_sha256=weights[arm])


def _result(out, key):
    return out / "results" / key["arm"] / key["domain"] / key["task"] / f"{key['seed']}.json"


def _record(out, key, row):
    path = _result(out, key)
    if not path.exists():
        return dict(identity=key, attempts=[], seconds=0.0, outcome=None)
    record = unseal(path)
    attempts, outcome = record["attempts"], record["outcome"]
    if (record["identity"] != key or not key["weight_sha256"]
            or not 1 <= len(attempts) <= MAX_RESETS or not np.isfinite(record["seconds"]) or record["seconds"] < 0
            or any(not isinstance(s, str) or not s for s in attempts)):
        raise ValueError(f"Bad identity or reset log: {path}")
    if outcome is not None:
        steps = outcome["controls"]
        if (attempts[-1] != "completed" or type(outcome["success"]) is not bool
                or type(steps) is not int or not 0 < steps <= key["step_limit"]
                or (not outcome["success"] and steps != key["step_limit"])
                or type(outcome["chunks"]) is not int or outcome["chunks"] != (steps + 23) // 24
                or not _digest(outcome["first_chunk_sha256"]) or outcome["noise_sha256"] != NOISE
                or outcome["initial"] != row["initial"]):
            raise ValueError(f"Invalid verdict, horizon, noise, or physical reset: {path}")
    elif "completed" in attempts:
        raise ValueError(f"Lost completed verdict: {path}")
    return record


def collect(out, plan, domain, task, count, arms):
    """One CSV-ready row per requested arm and registered episode, including missing starts."""
    p = panel_for(out, plan, domain, task)
    if not _lock(out).is_file():
        return []
    if not 1 <= count <= plan["size"] or len(set(arms)) != len(arms):
        raise ValueError("Invalid prefix or arms")
    weights = _weights(out, plan, arms)
    rows = []
    for row in p["accepted"][:count]:
        for arm in arms:
            key = _key(p, row, arm, weights)
            rec = _record(out, key, row)
            outcome = rec["outcome"] or {}
            attempts = len(rec["attempts"])
            status = "ok" if outcome else ("missing" if attempts == MAX_RESETS else "pending")
            flat = {k: v for k, v in key.items() if k != "order"}
            flat.update({k: outcome.get(k) for k in ("success", "controls", "chunks", "noise_sha256", "first_chunk_sha256")})
            rows.append(dict(**flat, status=status, attempts=attempts, seconds=rec["seconds"],
                             reason="" if outcome else " | ".join(rec["attempts"])))
    return rows


@torch.inference_mode()
def _rollout(policy, arm, env, row, observation, initial, limit):
    policy.policy.reset()
    chunks = 0
    while not env.eval_success and env.take_action_cnt < limit:
        step = int(env.take_action_cnt)
        if step % 24 == 0:
            inputs = observe(env) if step else observation
            actions = policy.actions(arm, *inputs, row["instruction"])
            if (actions.shape != (32, 14) or actions.dtype != np.float32 or not np.isfinite(actions).all()
                    or policy.noise_sha256 != NOISE):
                raise ValueError("Wrong Fast-WAM actions or realized CPU seed-0 noise")
            if step == 0:
                first = hashlib.sha256(actions.tobytes()).hexdigest()
            chunks += 1
        with contextlib.redirect_stdout(io.StringIO()):
            env.take_action(actions[step % 24].copy(), action_type="qpos")
        if env.take_action_cnt != step + 1:
            raise RuntimeError("Unexpected simulator step count")
    if bool(env.eval_success) != bool(env.check_success()):
        raise RuntimeError("Inconsistent terminal verdict")
    return dict(initial=initial, success=bool(env.eval_success), controls=int(env.take_action_cnt),
                chunks=chunks, first_chunk_sha256=first, noise_sha256=NOISE)


def _attempt(policy, env, cfg, row, key, unstable):
    # Replay the expert on this same object to restore task-specific verdict
    # state, then reset again exactly as during physical registration.
    info, reason = _expert(env, row["episode"], row["seed"], cfg, unstable)
    if info is None:
        return None, f"expert replay {reason}"
    if info != row["scene"]:
        return None, f"expert replay scene mismatch: {info}"
    try:
        try:
            observation, initial = _initial(env, cfg, row, key["step_limit"])
        except unstable as exc:
            return None, f"unstable setup: {exc}"
        if initial != row["initial"]:
            diff = [k for k in initial if initial[k] != row["initial"].get(k)]
            return None, f"initial mismatch {diff}, observed={digest_object(initial)}"
        return _rollout(policy, key["arm"], env, row, observation, initial, key["step_limit"]), "completed"
    finally:
        env.close_env(clear_cache=True)


def evaluate_one(out, key, row, policy, env, cfg, unstable):
    rec = _record(out, key, row)
    path = _result(out, key)
    while rec["outcome"] is None and len(rec["attempts"]) < MAX_RESETS:
        # Reserve BEFORE resetting: a crash never grants a fresh set of five.
        rec["attempts"].append("interrupted before verdict")
        seal(path, rec)
        start = time.monotonic()
        try:
            rec["outcome"], rec["attempts"][-1] = _attempt(policy, env, cfg, row, key, unstable)
        except Exception as exc:
            rec["attempts"][-1] = f"exception {type(exc).__name__}: {exc}"
            raise
        finally:
            rec["seconds"] += time.monotonic() - start
            seal(path, rec)
        print(f"[reset] {path} {len(rec['attempts'])}/{MAX_RESETS} {rec['attempts'][-1]}", flush=True)
    _record(out, key, row)


def worker(out, plan, domain, task, count, arms):
    """One task/domain per process. The launcher holds the exclusive run lock."""
    if os.environ.get("VLM_WAM_STEP_LIMIT_SCALE") != "1.0":
        raise ValueError("Full horizons required")
    p = panel_for(out, plan, domain, task)
    if not arms:
        if count != plan["size"]:
            raise ValueError("Register the full panel first")
        if len(p["accepted"]) == count:
            return
    else:
        if list(arms) not in GROUPS or not _lock(out).is_file():
            raise ValueError("Both domains must be locked before evaluation")
        weights = _weights(out, plan, arms)
        if any(not weights[a] for a in arms):
            raise ValueError("Missing branch weights")
        entries = collect(out, plan, domain, task, count, arms)
        todo = {(r["episode"], r["arm"]) for r in entries if r["status"] == "pending"}
        if not todo:
            return
    cfg = load_config()
    root = cfg["paths"]["robotwin_root"]
    os.chdir(root)
    sys.path[:0] = [str(root), str(root / "script"), str(root / "description/utils")]
    env = getattr(importlib.import_module(f"envs.{task}"), task)()
    fixed_clutter_bounds(env)
    sim = run.sim_config(root, task, domain)
    dr = sim["domain_randomization"]
    if (sim["task_config"] != p["task_config"]
            or (domain == "clean" and (dr["clean_background_rate"] != 1 or any(
                v for k, v in dr.items() if k != "clean_background_rate")))
            or (domain == "random" and not dr["cluttered_table"])):
        raise ValueError(f"Unexpected domain settings: {dr}")
    generator, lang = run.load_language(cfg["paths"]["description_root"])
    if lang != plan["language"] or not lang["commit"]:
        raise ValueError("Official language changed")
    if not arms:
        screen(out, plan, p, env, sim, generator)
        return

    from deployment import EvaluationPolicy
    from envs.utils.create_actor import UnStableError
    instructions = [r["instruction"] for r in p["accepted"][:count]]
    with EvaluationPolicy(cfg, out, plan, arms, instructions) as policy:
        if any(getattr(policy.policy, k) != v for k, v in CONTROL.items()):
            raise ValueError("Fast-WAM controls changed")
        for row in p["accepted"][:count]:
            i = row["episode"]
            for arm in order(arms[0], i):
                if (i, arm) in todo:
                    evaluate_one(out, _key(p, row, arm, weights), row, policy, env, sim, UnStableError)
                    gc.collect()
