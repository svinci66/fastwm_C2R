"""Compact Clean moments. Camera order is head, left wrist, right wrist throughout."""
from functools import lru_cache
from io import BytesIO
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .materials import ATLAS, TABLE, TABLE_Z, Scene

VIEWS = ("head_camera", "left_camera", "right_camera")
LABELS = {"background": 0, "table": 1, "wall": 2, "task_objects": 3, "robot": 4}


def records(prepared_root, split="train"):
    if split not in {"train", "holdout"}:
        raise ValueError(f"Unknown split {split}")
    with (Path(prepared_root) / "manifest.jsonl").open() as stream:
        return [r for line in stream if (r := json.loads(line))["split"] == split]


def decode_rgb(encoded):
    # RoboTwin's collector feeds RGB directly to OpenCV's BGR JPEG writer.
    with Image.open(BytesIO(bytes(encoded))) as im:
        return np.ascontiguousarray(np.asarray(im.convert("RGB"))[:, :, ::-1])


def world_xy(labels, category, intrinsic, extrinsic, quantile=.5):
    yy, xx = np.nonzero(labels == category)
    if not len(xx):
        return None
    x, y = np.median(xx), np.quantile(yy, quantile)
    i = np.argmin((xx-x)**2 + (yy-y)**2)
    rot, trans = extrinsic[:, :3], extrinsic[:, 3]
    origin = -rot.T @ trans
    ray = rot.T @ np.linalg.solve(intrinsic, np.array([xx[i], yy[i], 1.0]))
    return (origin + ray * ((TABLE_Z - origin[2]) / ray[2]))[:2]


def calibration(h5, frame):
    return tuple(np.stack([np.asarray(h5[f"observation/{view}/{key}"][frame], np.float32)
                           for view in VIEWS]) for key in ("intrinsic_cv", "extrinsic_cv"))


def anchors(labels, intrinsics, extrinsics):
    center = world_xy(labels[0], 3, intrinsics[0], extrinsics[0])
    if center is None:
        raise ValueError("Initial head camera has no registered task entity")
    wrists = [world_xy(labels[i], TABLE, intrinsics[i], extrinsics[i], .72) for i in (1, 2)]
    return {"target_xy": center.tolist(), "wrist_xy": [p.tolist() for p in wrists if p is not None]}


def write_frame(root, episode, slot, archive, labels, scene_seed, scene_anchors):
    """Save original JPEG bytes, exact label IDs, intrinsics/extrinsics and 14D state."""
    frame = episode["frame_indices"][slot]
    fname = Path("episodes") / episode["task"] / f"e{episode['episode']:03}" / f"f{frame:04}.npz"
    dest = Path(root) / fname
    dest.parent.mkdir(parents=True, exist_ok=True)
    intr, extr = calibration(archive, frame)
    encoded = {name: np.frombuffer(bytes(archive[f"observation/{name}/rgb"][frame]), np.uint8)
               for name in VIEWS}
    images = np.stack([decode_rgb(encoded[name]) for name in VIEWS])
    if images.shape != (3, 240, 320, 3) or labels.dtype != np.uint8 or labels.shape != images.shape[:-1] or labels.max() > 4:
        raise ValueError(f"Invalid Clean observation or entity IDs at {fname}")
    state = np.asarray(archive["joint_action/vector"][frame], np.float32)
    if state.shape != (14,) or not all(np.isfinite(x).all() for x in (state, intr, extr)):
        raise ValueError(f"Invalid proprioception or camera geometry at {fname}")
    tmp = dest.with_suffix(".partial.npz")
    np.savez_compressed(tmp, labels=labels, K=intr, extrinsic=extr, state=state, **encoded)
    tmp.replace(dest)
    return {k: episode[k] for k in ("task", "episode", "seed", "split")} | {
        "frame": frame, "file": fname.as_posix(), "scene_seed": scene_seed,
        "instruction": episode["instructions"][slot], **scene_anchors,
        "pixels_sha256": hashlib.sha256(images.tobytes()).hexdigest(),
        "labels_sha256": hashlib.sha256(labels.tobytes()).hexdigest(),
        "file_sha256": hashlib.sha256(dest.read_bytes()).hexdigest()
    }


def entity_grids(labels):
    # Preserve the sealed two independent float32 BOX reductions before summation.
    def region(category):
        parts = [np.asarray(Image.fromarray((im == category).astype(np.float32)).resize(size, Image.Resampling.BOX))
                 for im, size in zip(labels, ((20, 16), (10, 8), (10, 8)))]
        return np.concatenate((parts[0], np.concatenate(parts[1:], axis=1)))
    return region(3), region(4)


def foreground_grid(labels):
    obj, robot = entity_grids(labels)
    return np.clip(obj + robot, 0, 1)


def random_source(path):
    parts = [part.lower() for part in Path(path).resolve().parts]
    return any(part in {"random", "demo_random", "demo_randomized"} or
               part.startswith(("aloha-agilex_random", "aloha-agilex-random")) for part in parts)


@lru_cache(maxsize=2)
def texture_files(path):
    if random_source(path):
        raise ValueError("RoboTwin Random sources cannot be used for background textures")
    files = sorted(p for p in Path(path).rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"} and p.is_file())
    if not files or any(random_source(p) for p in files):
        raise ValueError("Provide a directory of sourced natural textures, separate from RoboTwin Random data")
    return files


def _load_texture(path, rng=None):
    with Image.open(path) as image:
        arr = np.asarray(image.convert("RGB").resize((ATLAS, ATLAS), Image.Resampling.BILINEAR))
    if rng is not None:
        k = int(rng.integers(0, 4))
        if k:
            arr = np.rot90(arr, k)
        if rng.random() < 0.5:
            arr = arr[:, ::-1]
        arr = np.ascontiguousarray(arr)
    return arr


@lru_cache(maxsize=16)
def scene_for(seed, split, variant, xy, wrists, background, aug_profile="v1", aug_epoch=0):
    is_dynamic = aug_profile in ("v2", "v3")
    eff_seed = seed + 1000003 * aug_epoch if is_dynamic else seed
    scene = Scene(eff_seed, split, variant, np.asarray(xy), [np.asarray(p) for p in wrists], aug_profile=aug_profile)
    if background:
        paths = texture_files(background)
        if is_dynamic:
            rng = np.random.default_rng([eff_seed, int(split == "holdout"), variant, 918273])
            wall_nat_prob = 0.65 if aug_profile == "v3" else 0.80
            if rng.random() < 0.80:
                scene.table_tex = _load_texture(paths[int(rng.integers(len(paths)))], rng)
            if rng.random() < wall_nat_prob:
                scene.wall_tex = _load_texture(paths[int(rng.integers(len(paths)))], rng)
        else:
            index = np.random.default_rng([seed, int(split == "holdout"), variant]).integers(len(paths))
            scene.table_tex = _load_texture(paths[index])
    return scene


def load_sample(prepared_root, row, variant=0, external_bg_dir=None, aug_profile="v1", aug_epoch=0):
    if variant not in (0, 1, 2, 3):
        raise ValueError("Variants 0 through 3 represent identity and three augmented copies")
    with np.load(Path(prepared_root) / row["file"], allow_pickle=False) as frame:
        clean = np.stack([decode_rgb(frame[c]) for c in VIEWS])
        labels = frame["labels"]
        views = clean
        if variant:
            scene = scene_for(row["scene_seed"], row["split"], variant, tuple(row["target_xy"]),
                              tuple(map(tuple, row["wrist_xy"])), str(external_bg_dir or ""),
                              aug_profile, int(aug_epoch) if aug_profile in ("v2", "v3") else 0)
            views = np.stack([scene.render(*args)[0] for args in zip(clean, labels, frame["K"], frame["extrinsic"])])
        obj, robot = entity_grids(labels)
        return {"clean": clean, "views": views, "foreground": np.clip(obj + robot, 0, 1),
                "entities": np.stack((obj, robot)),
                "state": frame["state"], "instruction": row["instruction"]}
