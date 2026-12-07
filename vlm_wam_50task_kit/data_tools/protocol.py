"""Episode-level Clean registration and official seen-language selection."""
from functools import lru_cache
import hashlib
import re
from pathlib import Path

import h5py
import numpy as np

from .frames import VIEWS, random_source
from .manifest import load_json

LIMITS = dict(mae=3., fg_mae=12., edge_mae=18., target_mae=22., K=.001,
              extrinsic=.003, frac_pixels_over30=.025, joint_max_abs=2e-5)
HOLDOUT = frozenset({9, 11, 27, 28, 37})
N_FRAMES = 12
LANGUAGE = Path(__file__).resolve().parents[1] / "evaluation/official_language"
CONFLICT = re.compile(r"\b(without|not|never|avoid|either|ignore|wrong|instead)\b|\bsame\s+arm\b", re.I)
ARM = re.compile(r"\b(left|right)(?:\s*-\s*|\s+)(?:arm|hand|gripper|manipulator)\b", re.I)
PLACEHOLDER = re.compile(r"\{[^{}]+\}")


def clean_folder(root, task):
    if not re.fullmatch(r"[a-zA-Z0-9_]+", task):
        raise ValueError(f"Invalid task name {task!r}")
    candidates = [Path(root) / task / name for name in ("aloha-agilex_clean_50", "demo_clean")]
    existing = [p for p in candidates if p.is_dir()]
    if len(existing) != 1 or random_source(existing[0]):
        raise ValueError(f"Expected one Clean archive for {task}, found {existing}")
    return existing[0]


def task_names(root, robotwin, requested=None, require_all=False):
    root = Path(root)
    names = set(requested) if requested else {p.name for p in root.iterdir() if p.is_dir() and
                                              any((p / n).is_dir() for n in ("aloha-agilex_clean_50", "demo_clean"))}
    if require_all:
        official = {p.stem for p in (LANGUAGE / "task_instruction").glob("*.json")}
        if len(official) != 50 or official != names:
            raise ValueError(f"Expected the official 50 tasks, missing={sorted(official - names)}, extra={sorted(names - official)}")
    if not names:
        raise ValueError(f"No Clean tasks available under {root}")
    return sorted(names)


@lru_cache(maxsize=1024)
def object_values(descriptions, value):
    if not isinstance(value, str) or "/" not in value:
        return [str(value)]
    path = (descriptions / (value + ".json")).resolve()
    if descriptions.resolve() not in path.parents:
        raise ValueError(f"Invalid object description {value}")
    return ["the " + t for t in load_json(path)["seen"]] if path.is_file() else []


def bound_templates(task, info, robotwin):
    """Match rendered multi-arm templates against the actual role-to-arm assignments."""
    descriptions = LANGUAGE if (LANGUAGE / "task_instruction" / (task + ".json")).is_file() else Path(robotwin) / "description"
    template_file = descriptions / "task_instruction" / (task + ".json")
    if not template_file.is_file():
        return None
    options = {}
    for key, val in info.items():
        if re.fullmatch(r"\{[a-z]\}", key) and val in ("left", "right"):
            options[key] = re.escape(f"the {val} arm")
        else:
            choices = object_values(descriptions / "objects_description", val)
            if choices:
                options[key] = "(?:" + "|".join(re.escape(s) for s in choices) + ")"
    templates = load_json(template_file)["seen"]
    patterns = []
    for text in templates:
        if ARM.search(text):
            # A literal handedness bypasses the episode arm placeholders.
            continue
        keys = PLACEHOLDER.findall(text)
        if not set(keys) <= options.keys():
            continue
        pieces = re.split(r"(\{[^{}]+\})", text)
        patterns.append("".join(options.get(s, re.escape(s)) for s in pieces))
    return re.compile("|".join("(?:" + p + ")" for p in patterns), re.I) if patterns else None


def clean_instructions(seen, info, task, robotwin):
    if not isinstance(seen, list) or any(not isinstance(s, str) for s in seen):
        raise ValueError("Official seen instructions must be an array of strings")
    arm_values = {val for key, val in info.items()
                  if re.fullmatch(r"\{[a-z]\}", key) and val in ("left", "right")}
    multi = bound_templates(task, info, robotwin) if len(arm_values) > 1 else None
    accepted = set()
    for text in seen:
        text = text.strip()
        if not text or CONFLICT.search(text) or PLACEHOLDER.search(text):
            continue
        # Spatial references such as "on the left side of the table" are not arm labels.
        sides = {s.lower() for s in ARM.findall(text)}
        if sides and arm_values:
            if not sides <= arm_values:
                continue
            if len(arm_values) > 1 and (multi is None or not multi.fullmatch(text)):
                continue
        accepted.add(text)
    return sorted(accepted)


def index_task(root, robotwin, task):
    directory = clean_folder(root, task)
    scenes = load_json(directory / "scene_info.json")
    seeds = [int(s) for s in (directory / "seed.txt").read_text().split()]
    if len(seeds) != 50 or set(scenes) != {f"episode_{i}" for i in range(50)}:
        raise ValueError(f"{task} needs 50 complete Clean episodes for the 45/5 split")
    rows = []
    for ep, seed in enumerate(seeds):
        scene = scenes[f"episode_{ep}"]
        if scene.get("cluttered_table_info") or any(scene.get("texture_info", {}).values()):
            raise ValueError(f"{task}/{ep} has randomized scene metadata")
        info = scene["info"]
        raw = load_json(directory / "instructions" / f"episode{ep}.json")["seen"]
        good = clean_instructions(raw, info, task, robotwin)
        if not good:
            raise ValueError(f"No conflict-free official seen instructions for {task}/{ep}")
        archive = directory / "data" / f"episode{ep}.hdf5"
        traj = directory / "_traj_data" / f"episode{ep}.pkl"
        if not traj.is_file() or any(random_source(p) for p in (archive, traj)):
            raise ValueError(f"Missing Clean controls or invalid source for {task}/{ep}")
        with h5py.File(archive) as h:
            n = len(h["joint_action/vector"])
            if n < N_FRAMES or any(len(h[f"observation/{v}/{k}"]) != n for v in VIEWS
                                    for k in ("rgb", "intrinsic_cv", "extrinsic_cv")):
                raise ValueError(f"Invalid camera or joint sequence for {task}/{ep}")
        rows.append(dict(task=task, episode=ep, seed=seed, length=n, info=info,
                         source=archive.relative_to(root).as_posix(), controls=traj.relative_to(root).as_posix(),
                         split="holdout" if ep in HOLDOUT else "train",
                         frame_indices=np.linspace(0, n-1, N_FRAMES).round().astype(int).tolist(),
                         seen_count=len(raw), clean_seen=good,
                         instructions=[good[(ep*7+i) % len(good)] for i in range(N_FRAMES)]))
    return rows


def scene_seed(task, episode):
    return int.from_bytes(hashlib.sha256(task.encode()).digest()[:4], "little") * 100 + episode
