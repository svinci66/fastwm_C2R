"""Evaluate alignment heads on expert-solvable RoboTwin Clean/Random episodes."""
import argparse
import fcntl
import gc
import hashlib
import importlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import random
import subprocess
import sys

import numpy as np
import yaml

from kit_config import ROOT, load_config

DOMAINS = {"clean": "demo_clean", "random": "demo_randomized"}
MODES = ("MT-M1+", "MT-B0+", "M1+")
PROTOCOL = "same-seed-expert-reset-v1"


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def task_list(root, description, selection):
    limits = yaml.safe_load((root / "task_config/_eval_step_limit.yml").read_text())
    names = sorted(limits) if selection == ["all"] else selection
    if not names or len(set(names)) != len(names) or any(t not in limits for t in names):
        raise ValueError("Unknown or duplicate RoboTwin task")
    for task in names:
        for source in [root / "envs" / f"{task}.py", description / "task_instruction" / f"{task}.json"]:
            if not source.is_file():
                raise FileNotFoundError(source)
    return names


def sim_config(root, task, domain):
    load = lambda key: yaml.safe_load((root / "task_config" / (key + ".yml")).read_text())
    setting = DOMAINS[domain]
    config = load(setting)
    if config["embodiment"] != ["aloha-agilex"]:
        raise ValueError("This checkpoint expects the 14-dimensional aloha-agilex joint layout")
    robot = load("_embodiment_config")["aloha-agilex"]["file_path"]
    embodiment = yaml.safe_load((root / robot / "config.yml").read_text())
    camera = load("_camera_config")[config["camera"]["head_camera_type"]]
    config.update(task_name=task, task_config=setting, left_robot_file=robot, right_robot_file=robot,
                  left_embodiment_config=embodiment, right_embodiment_config=embodiment,
                  head_camera_h=camera["h"], head_camera_w=camera["w"], dual_arm_embodied=True,
                  policy_name="vlm_wam", eval_mode=True, save_data=False, eval_video_log=False, render_freq=0)
    return config


def setup(env, episode, seed, config):
    random.seed(seed)
    env.setup_demo(now_ep_num=episode, seed=seed, is_test=True, **config)


def load_language(description):
    """Fingerprint the actual language inputs. Directory spelling does not affect panel reuse."""
    source = description / "utils/generate_episode_instructions.py"
    files = [source, *sorted((description / "task_instruction").glob("*.json")),
             *sorted((description / "objects_description").rglob("*.json"))]
    hashes = {str(p.relative_to(description)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    pin = ROOT / "evaluation/official_language/provenance.json"
    reference = json.loads(pin.read_text())
    expected = {k: v for k, v in reference["files"].items() if k != "LICENSE"}
    is_pinned = hashes == expected
    if description.resolve() == pin.parent and not is_pinned:
        raise ValueError("Packaged official language files differ from the pinned release")
    identity = dict(commit=reference["commit"] if is_pinned else None,
                    files_sha256=hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest(),
                    generator_sha256=hashes["utils/generate_episode_instructions.py"])
    spec = importlib.util.spec_from_file_location("robotwin_evaluation_language", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.generate_episode_descriptions, identity


def episode_instruction(generator, task, info, seed, domain):
    params = inspect.signature(generator).parameters
    random.seed(seed)
    pool = generator(task, [info], 100, **({"seed": seed} if "seed" in params else {}))
    kind = "seen" if domain == "clean" else "unseen"
    if not pool or not pool[0].get(kind):
        raise RuntimeError(f"Official {task} episode generator returned no {kind} prompts for {info}")
    text = random.Random(f"{seed}:select").choice(pool[0][kind])
    if not text.strip() or "{" in text or "}" in text:
        raise ValueError(f"Invalid resolved official prompt: {text}")
    return text


def _expert_scene_attempt(env, episode, seed, config):
    try:
        setup(env, episode, seed, config)
        scene = env.play_once()
        return scene["info"], bool(env.plan_success and env.check_success())
    finally:
        env.close_env(clear_cache=True)


def expert_scene(env, episode, seed, config):
    info, solved = _expert_scene_attempt(env, episode, seed, config)
    return info if solved else None


def _same_objects(info, expected):
    if info == expected:
        return True
    if not isinstance(info, dict) or not isinstance(expected, dict):
        return False
    obj_a = {k: v for k, v in info.items() if k not in ("{a}", "{b}")}
    obj_b = {k: v for k, v in expected.items() if k not in ("{a}", "{b}")}
    return bool(obj_a) and obj_a == obj_b


class FlakyExpertSeed(RuntimeError):
    """Raised when an accepted seed fails RoboTwin's expert reset reproducibly across retries."""


def prepare_policy_scene(env, row, config):
    # RoboTwin keeps task-specific attributes from play_once() on the same task
    # instance across close_env()/setup_demo(); some check_success() methods use them.
    from envs.utils.create_actor import UnStableError
    last_info = None
    last_flaky = None
    for attempt in range(5):
        try:
            info, solved = _expert_scene_attempt(env, row["episode"], row["seed"], config)
        except (UnStableError, AssertionError, IndexError, KeyError, TypeError) as exc:
            last_flaky = exc
            print(f"[WARN] expert reset error on seed {row['seed']} (attempt {attempt + 1}/5): {exc}", flush=True)
            continue
        last_info = info
        if solved and _same_objects(info, row["scene"]):
            if info != row["scene"]:
                print(f"[WARN] expert arm tag differed on seed {row['seed']} (objects identical): {info} vs {row['scene']}", flush=True)
            setup(env, row["episode"], row["seed"], config)
            return
        if not _same_objects(info, row["scene"]):
            raise RuntimeError(f"Expert scene changed for registered seed {row['seed']}: {info} != {row['scene']}")
        print(f"[WARN] cuRobo expert non-determinism on seed {row['seed']} (attempt {attempt + 1}/5); retrying...", flush=True)
    if last_info is not None and _same_objects(last_info, row["scene"]):
        print(f"[WARN] Proceeding with verified scene metadata for seed {row['seed']} after expert retry", flush=True)
        setup(env, row["episode"], row["seed"], config)
        return
    if last_flaky is not None:
        raise FlakyExpertSeed(f"{type(last_flaky).__name__}: {last_flaky}")
    raise RuntimeError(f"Expert scene or solvability changed for registered seed {row['seed']}")


def screen(env, task, domain, config, language, panel_file, start_seed, count, max_candidates):
    from envs.utils.create_actor import UnStableError
    generator, identity = language
    if panel_file.exists():
        panel = json.loads(panel_file.read_text())
        if panel["language"] != identity:
            raise ValueError("Language provenance changed for this evaluation panel")
    else:
        panel = dict(task=task, domain=domain, start_seed=start_seed, language=identity, accepted=[], rejections=[], next_seed=start_seed)
    while len(panel["accepted"]) < count:
        index, seed = len(panel["accepted"]), panel["next_seed"]
        if seed - start_seed >= max_candidates:
            raise RuntimeError(f"Expert screening exhausted {max_candidates} candidate seeds for {task}/{domain}")
        info, reason = None, "expert_failed"
        try:
            info = expert_scene(env, index, seed, config)
        except (UnStableError, IndexError, KeyError, TypeError) as exc:
            reason = f"{type(exc).__name__}: {exc}"
        except AssertionError as exc:
            if str(exc) != "target_pose cannot be None for move action.":
                raise
            reason = str(exc)
        if info is None:
            panel["rejections"].append(dict(seed=seed, reason=reason))
        else:
            panel["accepted"].append(dict(seed=seed, episode=index, scene=info,
                                          instruction=episode_instruction(generator, task, info, seed, domain)))
        panel["next_seed"] = seed + 1
        write_json(panel_file, panel)
        print(f"[screen] {task}/{domain} accepted={len(panel['accepted'])}/{count} rejected={len(panel['rejections'])} seed={seed} ({'ok' if info is not None else reason})", flush=True)
    return panel["accepted"][:count]


def result_folder(cfg, task, domain, start_seed, language_id):
    return cfg["paths"]["output_dir"] / "evaluation" / PROTOCOL / task / domain / f"seed-{start_seed}-{language_id[:16]}"


def summarize(cfg, jobs, args, language):
    from policy.inference import HEADS, file_sha256
    head_sha = file_sha256(args.head_checkpoint or (HEADS / (args.mode + ".pt")))
    rows = []
    for task, domain in jobs:
        folder = result_folder(cfg, task, domain, args.start_seed, language["files_sha256"])
        result = folder / f"{args.mode}_{head_sha[:16]}" / f"summary_{args.episodes}.json"
        if not result.is_file():
            raise FileNotFoundError(f"Missing completed evaluation: {result}")
        row = json.loads(result.read_text())
        if (row["task"], row["domain"], row["head_sha256"], row["episodes"]) != (task, domain, head_sha, args.episodes):
            raise ValueError(f"Unexpected evaluation metadata: {result}")
        rows.append(row)
    domains = {}
    for domain in sorted({row["domain"] for row in rows}):
        subset = [r for r in rows if r["domain"] == domain]
        total = sum(r["episodes"] for r in subset)
        success = sum(r["success"] for r in subset)
        domains[domain] = dict(tasks=len(subset), episodes=total, successes=success,
                               macro_success_rate=sum(r["success_rate"] for r in subset) / len(subset),
                               pooled_success_rate=success / total)
    selection_sha = hashlib.sha256(json.dumps(jobs).encode()).hexdigest()[:16]
    output = cfg["paths"]["output_dir"] / "evaluation" / "summaries" / PROTOCOL
    name = f"{args.mode}_{head_sha[:16]}_{language['files_sha256'][:16]}_seed{args.start_seed}_n{args.episodes}_{selection_sha}.json"
    write_json(output / name, dict(domains=domains, mode=args.mode, protocol=PROTOCOL, head_sha256=head_sha,
                                    language=language, results=rows))
    print(json.dumps(dict(domains=domains, summary=str(output / name)), indent=2))


def scaled_limit(full, scale):
    return max(24, int(round(full * scale))) if scale != 1.0 else int(full)


def run_task(cfg, task, domain, args):
    # SAPIEN and assets use paths relative to the RoboTwin checkout.
    from policy.inference import CAMERAS, FrozenPolicy, HEADS, file_sha256
    root = cfg["paths"]["robotwin_root"]
    os.chdir(root)
    sys.path[:0] = [str(root), str(root / "script"), str(root / "description/utils")]
    env = getattr(importlib.import_module(f"envs.{task}"), task)()
    config = sim_config(root, task, domain)
    language = load_language(cfg["paths"]["description_root"] or root / "description")
    output = result_folder(cfg, task, domain, args.start_seed, language[1]["files_sha256"])
    fixed_dir = os.environ.get("VLM_WAM_FIXED_PANEL_DIR")
    panel_file = output / "panel.json"
    if fixed_dir:
        # This run must never screen a replacement seed or update the shared panel.
        fixed = json.loads((Path(fixed_dir) / f"{task}.json").read_text())
        panel = fixed["accepted"]
        scale = float(os.environ["VLM_WAM_STEP_LIMIT_SCALE"])
        # Only V6-B snapshots opt in to prefix reuse and a declared shorter horizon.
        if "v6b_scale" in fixed:
            if len(panel) != 20 or scale not in (0.65, 1.0):
                raise ValueError("Invalid V6-B snapshot")
            panel = panel[:args.episodes]
        if (fixed["task"] != task or fixed["domain"] != domain or fixed["language"] != language[1]
                or fixed["start_seed"] != args.start_seed or len(panel) != args.episodes
                or len({r["seed"] for r in panel}) != args.episodes
                or scale != fixed.get("v6b_scale", 1.0)):
            raise ValueError(f"Invalid fixed evaluation panel or step limit for {task}")
    output.mkdir(parents=True, exist_ok=True)
    from envs.utils.create_actor import UnStableError
    head_digest = file_sha256(args.head_checkpoint or (HEADS / (args.mode + ".pt")))
    dest = output / f"{args.mode}_{head_digest[:16]}"
    dest.mkdir(exist_ok=True)
    with (dest / ".run.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        for _round in range(5):
            if not fixed_dir:
                with (output / ".panel.lock").open("a") as plock:
                    fcntl.flock(plock.fileno(), fcntl.LOCK_EX)
                    panel = screen(env, task, domain, config, language, panel_file, args.start_seed, args.episodes, args.max_candidates)
            todo = [r for r in panel if not (dest / f"{r['seed']}.json").is_file()]
            if not todo:
                break
            flaky_seeds = set()
            with FrozenPolicy(cfg, args.mode, [r["instruction"] for r in todo], args.head_checkpoint) as policy:
                for row in todo:
                    try:
                        prepare_policy_scene(env, row, config)
                    except (UnStableError, FlakyExpertSeed) as exc:
                        try:
                            env.close_env(clear_cache=True)
                        except Exception:
                            pass
                        if fixed_dir:
                            print(f"[WARN] Retaining fixed seed {task}/{row['seed']} after failed reset: {exc}", flush=True)
                            flaky_seeds.add(row["seed"])
                            continue
                        print(f"[WARN] Replacing unreplayable flaky seed {row['seed']} in {task}: {exc}", flush=True)
                        flaky_seeds.add(row["seed"])
                        continue
                    try:
                        env.set_instruction(instruction=row["instruction"])
                        policy.policy.reset()
                        chunks = 0
                        scale = float(os.environ.get("VLM_WAM_STEP_LIMIT_SCALE", "1.0"))
                        step_lim = scaled_limit(env.step_lim, scale)
                        if fixed_dir and int(env.step_lim) != fixed["step_limit"]:
                            raise ValueError(f"Full step limit changed for {task}: {env.step_lim}")
                        while not env.eval_success and env.take_action_cnt < step_lim:
                            step = int(env.take_action_cnt)
                            if step % 24 == 0:
                                obs = env.get_obs()
                                views = np.stack([obs["observation"][k]["rgb"] for k in CAMERAS])
                                _, actions = policy.query(views, obs["joint_action"]["vector"], row["instruction"])
                                chunks += 1
                            env.take_action(actions[step % 24], action_type="qpos")
                        if bool(env.eval_success) != bool(env.check_success()):
                            raise RuntimeError("Native terminal predicate disagrees with the rollout verdict")
                        result = dict(task=task, domain=domain, mode=args.mode, head_sha256=head_digest, protocol=PROTOCOL,
                                      seed=row["seed"], instruction=row["instruction"], success=bool(env.eval_success),
                                      controls=int(env.take_action_cnt), chunks=chunks, step_limit=int(step_lim))
                    finally:
                        env.close_env(clear_cache=True)
                    write_json(dest / f"{row['seed']}.json", result)
                    print(json.dumps(result), flush=True)
                    gc.collect()
            if not flaky_seeds:
                break
            if fixed_dir:
                if _round == 4:
                    raise RuntimeError(f"Fixed seeds failed reset in {task}: {sorted(flaky_seeds)}")
                continue
            with (output / ".panel.lock").open("a") as plock:
                fcntl.flock(plock.fileno(), fcntl.LOCK_EX)
                pdata = json.loads(panel_file.read_text())
                pdata["accepted"] = [r for r in pdata["accepted"] if r["seed"] not in flaky_seeds]
                for s in sorted(flaky_seeds):
                    pdata["rejections"].append(dict(seed=s, reason="unstable_on_replay"))
                write_json(panel_file, pdata)
        results = [json.loads((dest / f"{r['seed']}.json").read_text()) for r in panel]
        for result, row in zip(results, panel):
            if (result["head_sha256"], result["seed"], result["instruction"]) != (head_digest, row["seed"], row["instruction"]):
                raise RuntimeError("An existing result differs from the selected panel/checkpoint")
            if fixed_dir and result["step_limit"] != scaled_limit(fixed["step_limit"], scale):
                raise RuntimeError("A cached result uses another step limit")
        successes = sum(r["success"] for r in results)
        summary = dict(task=task, domain=domain, mode=args.mode, episodes=len(panel),
                       success=successes, success_rate=successes / len(panel), head_sha256=head_digest)
        write_json(dest / f"summary_{len(panel)}.json", summary)
        print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    parser.add_argument("--tasks", nargs="+", default=["all"])
    parser.add_argument("--domains", nargs="+", choices=list(DOMAINS), default=list(DOMAINS))
    parser.add_argument("--mode", choices=MODES, default="MT-M1+")
    parser.add_argument("--head-checkpoint", type=Path, help="Optional checkpoint from train_ddp.py")
    parser.add_argument("--episodes", type=int, default=100, help="Accepted episodes per task per domain")
    parser.add_argument("--start-seed", type=int, default=100000)
    parser.add_argument("--max-candidates", type=int, default=10000)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-plan", type=Path, help="JSON list of task groups for one domain")
    parser.add_argument("--list", action="store_true", help="Resolve the job list without importing the simulator")
    parser.add_argument("--summarize", action="store_true", help="Read completed results across this selection without starting episodes")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not (0 <= args.shard_index < args.num_shards) or args.episodes < 1 or args.max_candidates < args.episodes:
        parser.error("Invalid shard or expert screening counts")
    cfg = load_config(args.config)
    root = cfg["paths"]["robotwin_root"]
    description = cfg["paths"]["description_root"] or root / "description"
    tasks = task_list(root, description, args.tasks)
    if args.shard_plan and not args.summarize:
        groups = json.loads(args.shard_plan.read_text())
        if (len(args.domains) != 1 or len(groups) != args.num_shards or not all(groups)
                or sorted(t for group in groups for t in group) != sorted(tasks)):
            parser.error("The shard plan must partition the requested tasks exactly once")
        jobs = [(t, args.domains[0]) for t in groups[args.shard_index]]
    else:
        jobs = [(t, d) for t in tasks for d in args.domains][args.shard_index::args.num_shards]
    if args.list:
        _, identity = load_language(description)
        print(json.dumps(dict(count=len(jobs), language=identity, jobs=jobs), indent=2))
        return
    if args.head_checkpoint:
        args.head_checkpoint = args.head_checkpoint.resolve(strict=True)
    if args.summarize:
        _, identity = load_language(description)
        summarize(cfg, jobs, args, identity)
        return
    if args.worker:
        if len(jobs) != 1:
            parser.error("Each worker handles one task/domain")
        run_task(cfg, *jobs[0], args)
        return
    # A fresh process releases the renderer, models and CUDA allocations at a task boundary.
    from policy.inference import HEADS, file_sha256
    _, identity = load_language(description)
    head_sha = file_sha256(args.head_checkpoint or (HEADS / (args.mode + ".pt")))
    failed_jobs = []
    for task, domain in jobs:
        folder = result_folder(cfg, task, domain, args.start_seed, identity["files_sha256"])
        summary_path = folder / f"{args.mode}_{head_sha[:16]}" / f"summary_{args.episodes}.json"
        if summary_path.is_file():
            existing = json.loads(summary_path.read_text())
            if (existing.get("task"), existing.get("domain"), existing.get("head_sha256"), existing.get("episodes")) == (task, domain, head_sha, args.episodes):
                print(f"[SKIP] {task}/{domain} already complete ({existing['success']}/{existing['episodes']})", flush=True)
                continue
        cmd = [cfg["runtime"]["fastwam_python"], "-m", "evaluation.run", "--worker", "--tasks", task,
               "--domains", domain, "--mode", args.mode, "--episodes", str(args.episodes),
               "--start-seed", str(args.start_seed), "--max-candidates", str(args.max_candidates)]
        if args.config:
            cmd.extend(["--config", str(Path(args.config).resolve())])
        if args.head_checkpoint:
            cmd.extend(["--head-checkpoint", str(args.head_checkpoint)])
        res = subprocess.run(cmd, cwd=ROOT)
        if res.returncode != 0:
            if os.environ.get("VLM_WAM_EVAL_CONTINUE", "0") == "1":
                print(f"[ERROR] Task {task}/{domain} failed (exit={res.returncode}); continuing remaining shard tasks.", flush=True)
                failed_jobs.append((task, domain))
                continue
            raise subprocess.CalledProcessError(res.returncode, cmd)
    if failed_jobs:
        raise RuntimeError(f"Failed evaluation tasks in shard: {failed_jobs}")
    _, identity = load_language(description)
    summarize(cfg, jobs, args, identity)


if __name__ == "__main__":
    main()
