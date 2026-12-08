"""Replay official demo_clean control trajectories and gate entity masks against archived pixels."""
from collections import Counter
from contextlib import contextmanager
import glob as _glob
import os
from pathlib import Path
import pickle
import sys
import traceback
from unittest.mock import patch

import cv2
import h5py
import numpy as np
import yaml

from .frames import VIEWS, anchors, calibration, decode_rgb, write_frame
from .manifest import load_json, write_json
from .protocol import LIMITS, N_FRAMES, scene_seed


class TrajectoryReader(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in {("numpy", "ndarray"), ("numpy", "dtype"),
                              ("numpy.core.multiarray", "_reconstruct"),
                              ("numpy._core.multiarray", "_reconstruct")}:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"Unexpected trajectory global {module}.{name}")


@contextmanager
def simulator_directory(root):
    # RoboTwin itself resolves some assets relative to cwd.
    previous = Path.cwd()
    old_path = sys.path[:]
    sys.path[:0] = [str(root), str(root/"script"), str(root/"description/utils")]
    try:
        os.chdir(root)
        yield
    finally:
        os.chdir(previous)
        sys.path[:] = old_path


def clean_config(sim, task, scratch):
    from eval_policy import get_embodiment_config

    def read_yaml(name):
        return yaml.safe_load((sim / "task_config" / f"{name}.yml").read_text())

    cfg = read_yaml("demo_clean")
    if cfg["embodiment"] != ["aloha-agilex"] or any(
        cfg["domain_randomization"].get(k) for k in ("random_background", "cluttered_table", "random_light",
            "random_table_height", "random_head_camera_dis", "random_embodiment", "crazy_random_light_rate")
    ):
        raise ValueError("Replay requires the nonrandomized aloha-agilex demo_clean config")
    robot = read_yaml("_embodiment_config")["aloha-agilex"]["file_path"]
    embodiment = get_embodiment_config(robot)
    cam = read_yaml("_camera_config")[cfg["camera"]["head_camera_type"]]
    cfg.update(task_name=task, task_config="demo_clean", policy_name="CleanReplay",
               left_robot_file=robot, right_robot_file=robot, dual_arm_embodied=True,
               left_embodiment_config=embodiment, right_embodiment_config=embodiment,
               head_camera_h=cam["h"], head_camera_w=cam["w"], render_freq=0,
               eval_mode=False, eval_video_log=False, save_data=False, save_freq=15,
               need_plan=False, save_path=str(scratch))
    return cfg


def entity_ids(actor):
    if isinstance(actor, (list, tuple)):
        return set().union(*(entity_ids(value) for value in actor))
    actor = getattr(actor, "actor", actor)
    if hasattr(actor, "get_links"):
        return {int(link.entity.per_scene_id) for link in actor.get_links()}
    return {int(getattr(actor, "entity", actor).per_scene_id)}


def setup_entities(env, row, config, whitelist):
    # All official tasks create the static room, robot, and cameras before load_actors().
    # Taking this difference also preserves fixed task objects such as racks, bins and switches.
    captured = {}
    load_actors = env.load_actors

    def trace_creation():
        before = {int(e.per_scene_id) for e in env.scene.get_entities()}
        result = load_actors()
        captured["task_ids"] = {int(e.per_scene_id) for e in env.scene.get_entities()} - before
        return result

    env.load_actors = trace_creation
    orig_glob = _glob.glob
    try:
        with patch.object(_glob, "glob", lambda *a, **k: sorted(orig_glob(*a, **k))):
            env.setup_demo(now_ep_num=row["episode"], seed=row["seed"], **config)
    finally:
        del env.load_actors
    names = {int(e.per_scene_id): e.name for e in env.scene.get_entities()}
    targets = captured["task_ids"]
    if whitelist is not None:
        if not isinstance(whitelist, list) or not whitelist or any(not isinstance(s, str) for s in whitelist):
            raise ValueError("A task whitelist must be a nonempty list of actor attributes or exact entity names")
        chosen = set()
        for name in whitelist:
            ids = entity_ids(getattr(env, name)) if hasattr(env, name) else {i for i, s in names.items() if s == name}
            if not ids or ids - targets:
                raise ValueError(f"Whitelist entry {name!r} does not identify task entities")
            chosen.update(ids)
        targets = chosen
    groups = {1: entity_ids(env.table), 2: entity_ids(env.wall), 3: targets,
              4: entity_ids(env.robot.left_entity) | entity_ids(env.robot.right_entity)}
    union = set().union(*groups.values())
    if any(not v for v in groups.values()) or union - names.keys() or len(union) != sum(map(len, groups.values())):
        raise ValueError("Invalid, overlapping or missing replay entity groups")
    lut = np.zeros(max(names) + 1, np.uint8)
    for label, group in groups.items():
        lut[list(group)] = label
    return lut, {k: sorted(v) for k, v in groups.items()}, names


def view_quality(live, archived, t, seg):
    jpeg = cv2.imencode(".jpg", live["rgb"])[1]
    pixels = cv2.imdecode(jpeg, cv2.IMREAD_COLOR)
    err = np.abs(pixels.astype(np.int16) - decode_rgb(archived["rgb"][t]).astype(np.int16)).mean(axis=2)
    fg = seg >= 3
    edge = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) != 0
    fields = dict(mae=float(err.mean()), frac_pixels_over30=float((err > 30).mean()),
                  K=float(np.abs(live["intrinsic_cv"] - archived["intrinsic_cv"][t]).max()),
                  extrinsic=float(np.abs(live["extrinsic_cv"] - archived["extrinsic_cv"][t]).max()))
    for key, mask in (("fg_mae", fg), ("edge_mae", edge), ("target_mae", seg == 3)):
        fields[key] = float(err[mask].mean()) if mask.any() else None
    return fields


def aligned_episode(root, dest, row, env, cfg, whitelist):
    lut, groups, names = setup_entities(env, row, cfg, whitelist)
    with (root / row["controls"]).open("rb") as stream:
        env.set_path_lst(dict(need_plan=False, **TrajectoryReader(stream).load()))
    cams = (env.cameras.static_camera_list[env.cameras.static_camera_name.index("head_camera")],
            env.cameras.left_camera, env.cameras.right_camera)
    requested = set(row["frame_indices"])
    masks, metrics, issues = [], [], set()
    observed = {k: 0.0 for k in LIMITS}
    t = -1
    with h5py.File(root / row["source"]) as archive:
        def capture():
            nonlocal t
            t += 1
            if t not in requested:
                return
            obs = env.get_obs()
            joint_err = float(np.abs(obs["joint_action"]["vector"] - archive["joint_action/vector"][t]).max())
            per_view, labels = [], []
            for camera, name in zip(cams, VIEWS):
                seg = lut[camera.get_picture("Segmentation")[:, :, 1].astype(np.int64)]
                fields = view_quality(obs["observation"][name], archive[f"observation/{name}"], t, seg)
                fields["joint_max_abs"] = joint_err
                for k, value in fields.copy().items():
                    if value is None:
                        continue
                    if not np.isfinite(value):
                        issues.add(f"nonfinite {k}")
                        fields[k] = None
                    else:
                        observed[k] = max(observed[k], value)
                per_view.append(dict(view=name, pixel_counts=np.bincount(seg.ravel(), minlength=5).tolist(), **fields))
                labels.append(seg)
            masks.append(np.stack(labels))
            metrics.append(dict(frame=t, views=per_view))

        env._take_picture = capture
        actual = env.play_once()["info"]
        success = bool(env.plan_success and env.check_success())
        if actual != row["info"]:
            issues.add("expert metadata differs")
        if not success:
            issues.add("official expert criterion failed")
        if t + 1 != row["length"] or len(masks) != N_FRAMES:
            issues.add("frame count")
        if not masks or not all(np.any(masks[0][0] == i) for i in (3, 4)):
            issues.add("foreground missing in initial head image")
        issues.update(k for k, v in observed.items() if v > LIMITS[k])
        frames = []
        if not issues:
            center = anchors(masks[0], *calibration(archive, row["frame_indices"][0]))
            seed = scene_seed(row["task"], row["episode"])
            frames = [write_frame(dest, row, i, archive, labels, seed, center) for i, labels in enumerate(masks)]
    return dict(passed=not issues, reasons=sorted(issues), registration_observed=observed, frames=frames,
                actual_frame_count=t+1, expert_success=success, entity_groups=groups, entity_names=names,
                registration_metrics=metrics)


def known_control_failure(exc):
    frame = traceback.extract_tb(exc.__traceback__)[-1]
    return Path(frame.filename).name == "_base_task.py" and "joint_path[self." in (frame.line or "")


def prepare_task(root, sim, dest, rows, whitelist, scratch):
    cv2.setNumThreads(1)
    pending, counts = [], Counter()
    for row in rows:
        out = dest / "episodes" / row["task"] / f"e{row['episode']:03}" / "registration.json"
        if not out.is_file():
            pending.append((row, out))
            continue
        previous = load_json(out)
        if any(previous[k] != row[k] for k in ("task", "episode", "split", "length", "seed", "info")):
            raise ValueError(f"Archive/provenance mismatch at {out}. Use a fresh prepared_dir.")
        if previous.get("object_whitelist") != whitelist:
            raise ValueError(f"Changed object whitelist at {out}. Set a fresh prepared_dir to regenerate masks.")
        if previous["passed"]:
            if len(previous["frames"]) != N_FRAMES or not all((dest / r["file"]).is_file() for r in previous["frames"]):
                raise ValueError(f"Incomplete frame bundle at {out}")
            counts[row["split"]] += 1

    if pending:
        skip_planner = os.environ.get("VLM_WAM_SKIP_REPLAY_PLANNER", "1") == "1"
        with simulator_directory(sim):
            import envs._base_task as _base_task_mod
            from eval_policy import class_decorator
            from envs.utils.create_actor import UnStableError
            cfg = clean_config(sim, rows[0]["task"], scratch)
            orig_set_planner = _base_task_mod.Robot.set_planner
            for row, out in pending:
                use_skip = skip_planner
                while True:
                    env = class_decorator(row["task"])
                    try:
                        if use_skip:
                            with patch.object(_base_task_mod.Robot, "set_planner", lambda self, scene: None):
                                qc = aligned_episode(root, dest, row, env, cfg, whitelist)
                        else:
                            qc = aligned_episode(root, dest, row, env, cfg, whitelist)
                        break
                    except AttributeError as exc:
                        if use_skip and "planner" in str(exc).lower():
                            use_skip = False
                            skip_planner = False
                            continue
                        raise
                    except UnStableError:
                        qc = dict(passed=False, reasons=["unstable scene during expert setup"], frames=[])
                        break
                    except IndexError as exc:
                        if not known_control_failure(exc):
                            raise
                        qc = dict(passed=False, reasons=["archived control path exhausted"], frames=[])
                        break
                    finally:
                        if "_take_picture" in vars(env):
                            del env._take_picture
                        try:
                            env.close_env(clear_cache=True)
                        except AttributeError:
                            if not use_skip:
                                raise
                write_json(out, {**row, "object_whitelist": whitelist, **qc})
                if qc["passed"]:
                    counts[row["split"]] += 1
                print(row["task"], row["episode"], "registered" if qc["passed"] else qc["reasons"], flush=True)
    if counts["train"] < 36 or counts["holdout"] < 1:
        msg = f"{rows[0]['task']} failed the fixed registration minimum: {dict(counts)}"
        if os.environ.get("VLM_WAM_ALLOW_PARTIAL_TASKS", "0") == "1":
            print(f"[WARN] {msg} (continuing remaining tasks)", flush=True)
            return
        raise ValueError(msg)
