"""D1. Replace up to two V3 solids with cross-task Clean training appearances."""
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import re

import cv2
import numpy as np

from data_tools.frames import VIEWS, decode_rgb, entity_grids, random_source, records, scene_for
from data_tools.materials import H, W, TABLE, WALL, TABLE_Z

# Only the audited initial views: one isolated component, or a clearly
# separated small can and large basket. Label 3 alone is not an instance ID.
SOURCES = {"adjust_bottle": ("bottle",), "open_laptop": ("laptop",),
           "place_can_basket": ("can", "basket")}
CONFLICTS = {
    "bottle": r"bottles?|pillbottles?|flasks?|vials?|thermos",
    "laptop": r"laptops?|computers?|notebooks?|macbooks?",
    "can": r"cans?|tins?|soda|cola|coke|pepsi|beverages?",
    "basket": r"baskets?|hampers?|bins?|dustbins?|tubs?|crates?",
}


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _crops(root, row, rejected):
    path = root / row["file"]
    if (row["split"] != "train" or row["frame"] != 0 or random_source(path)
            or not path.resolve().is_relative_to(root.resolve())
            or _sha(path.read_bytes()) != row["file_sha256"]):
        raise ValueError("Invalid D1 source: " + row["file"])
    with np.load(path, allow_pickle=False) as f:
        labels = f["labels"][0]
        rgb = decode_rgb(f[VIEWS[0]])
    count, ids, stats, _ = cv2.connectedComponentsWithStats(np.uint8(labels == 3), connectivity=8)
    components = sorted((i for i in range(1, count) if stats[i, 4] >= 100),
                        key=lambda i: stats[i, 4])
    kinds = SOURCES[row["task"]]
    if (len(components) != len(kinds) or any(20 < a < 100 for a in stats[1:, 4])
            or (len(kinds) == 2 and not (stats[components[0], 4] < 1800
                                         and stats[components[1], 4] >= 5000))):
        rejected["ambiguous"] += 1
        return
    for i, kind in zip(components, kinds):
        x, y, w, h, area = map(int, stats[i])
        mask = ids == i
        nearby = cv2.dilate(mask.astype("uint8"), np.ones((5, 5), "uint8")).astype(bool)
        if (min(x, y, W-x-w, H-y-h) < 3 or np.any(nearby & ~mask & (labels >= 3))
                or area < 700 or min(w, h) < 24 or area/(w*h) < .4
                or rgb[mask].std(axis=0).max() < 20):
            rejected["quality"] += 1
            continue
        region = np.s_[y-2:y+h+2, x-2:x+w+2]
        alpha = np.uint8(mask[region])
        rgba = np.dstack((rgb[region]*alpha[..., None], alpha*255))
        meta = {k: row[k] for k in ("task", "split", "episode", "seed", "file",
                                    "frame", "file_sha256")}
        meta.update(kind=kind, camera=VIEWS[0], component=i, bbox=[x, y, w, h],
                    pixels=area, sha256=_sha(rgba.tobytes()))
        yield meta, rgba


def build_bank(root, bank_path):
    """A reproducible NPZ. Reserve every fifth source trajectory for diagnostics.

    The reserve is at episode level. Reject near-identical crops across that
    boundary; this does not imply held-out physical asset identities.
    """
    root, path = Path(root), Path(bank_path)
    rows = [r for r in records(root, "train") if r["task"] in SOURCES and r["frame"] == 0]
    held = records(root, "holdout")
    for key in ("episode", "seed", "file"):
        train_ids = {(r["task"], r[key]) for r in rows}
        held_ids = {(r["task"], r[key]) for r in held}
        if len(train_ids) != len(rows) or train_ids & held_ids:
            raise ValueError("Non-disjoint or duplicate D1 source " + key)
    rejected = Counter()
    candidates = []
    for task in sorted(SOURCES):
        group = sorted((r for r in rows if r["task"] == task), key=lambda r: r["episode"])
        for index, row in enumerate(group):
            for meta, rgba in _crops(root, row, rejected):
                meta["reserved"] = index % 5 == 4
                thumb = cv2.resize(rgba, (24, 24), interpolation=cv2.INTER_AREA)
                candidates.append((meta, rgba, thumb.astype(np.float32)))
    archive, items = {}, []
    for meta, rgba, thumb in candidates:
        if not meta["reserved"] and any(
                m["reserved"] and m["kind"] == meta["kind"]
                and float(np.mean((thumb-ref)**2)) <= 8**2 for m, _, ref in candidates):
            rejected["near_reserved"] += 1
            continue
        meta["key"] = f"crop_{len(items):04d}"
        archive[meta["key"]] = rgba
        items.append(meta)
    counts = Counter(m["kind"] for m in items if not m["reserved"])
    reserved = Counter(m["kind"] for m in items if m["reserved"])
    if set(counts) != set(CONFLICTS) or set(reserved) != set(CONFLICTS):
        raise ValueError(f"Insufficient D1 source coverage: {counts} / {reserved}")
    metadata = dict(version=1, manifest_sha256=_sha((root/"manifest.jsonl").read_bytes()),
                    counts=dict(counts), reserved=dict(reserved), rejected=dict(rejected), items=items)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, metadata=json.dumps(metadata, sort_keys=True), **archive)
    tmp.replace(path)
    _load.cache_clear()
    return metadata


@lru_cache(maxsize=1)
def _load(path):
    groups = defaultdict(list)
    with np.load(path, allow_pickle=False) as bank:
        metadata = json.loads(bank["metadata"].item())
        for item in metadata["items"]:
            if item["reserved"]:
                continue
            crop = bank[item["key"]]
            if (item["split"] != "train" or item["kind"] not in SOURCES[item["task"]]
                    or _sha(crop.tobytes()) != item["sha256"]):
                raise ValueError("D1 source mismatch")
            sprite = crop.astype(np.float32)
            sprite[..., 3] /= 255
            groups[item["kind"]].append((item, sprite))
    return groups


def _donors(row, path, rng):
    words = (row["task"].replace("_", " ") + " " + row["instruction"]).lower()
    groups = _load(str(path))
    for kind in rng.permutation(sorted(groups)):
        if re.search(r"\b(?:" + CONFLICTS[kind] + r")\b", words):
            continue
        options = groups[kind]
        meta, sprite = options[int(rng.integers(len(options)))]
        if meta["task"] != row["task"]:
            yield meta, sprite


class _View:
    """Use V3's projected faces and draw order for both visibility and rendering."""
    def __init__(self, scene, labels, K, extr):
        self.K, self.extr = K, extr
        self.projection = scene.project_solids(K, extr)
        self.allowed = (labels == TABLE) | ((labels == WALL) & scene.paint_wall)
        self.front = np.full((H, W), -1, np.int16)
        self.faces = defaultdict(list)
        for _, poly, _, j in sorted(self.projection[1], key=lambda p: p[0], reverse=True):
            cv2.fillConvexPoly(self.front, poly, j)
            self.faces[j].append(poly)
        self.hide = set()
        self.overlays = []
        self.taken = np.zeros((H, W), bool)

    def geometry(self, j, item):
        faces = self.faces.get(j)
        if not faces:
            return None
        x, y, w, h = cv2.boundingRect(np.concatenate(faces))
        if x >= W or y >= H or x+w <= 0 or y+h <= 0:
            return None
        if max(w, h) > 420 or len(faces) != len(item.faces):
            return False
        # Full support before clipping, versus the visible painted pixels.
        support = np.zeros((h, w), np.uint8)
        offset = np.array([x, y], np.int32)
        for poly in faces:
            cv2.fillConvexPoly(support, poly-offset, 1)
        area = cv2.countNonZero(support)
        region = np.s_[max(y, 0):y+h, max(x, 0):x+w]
        visible = np.count_nonzero(self.allowed[region] & (self.front[region] == j))
        if visible < 50 and area < 100:
            return None
        if visible < .5*area:
            return False
        # Project a single shared world anchor, correcting for camera roll.
        z = (TABLE_Z + float(item.points[:, 2].max()))/2
        cam = self.extr[:, :3] @ np.array([*item.position, z]) + self.extr[:, 3]
        if cam[2] <= .005:
            return False
        center = (self.K @ cam)[:2] / cam[2]
        up = self.K @ self.extr[:, 2]
        vertical = up[:2] - up[2]*center
        if np.linalg.norm(vertical) > .28*self.K[1, 1]:
            roll = math.atan2(vertical[0], -vertical[1])
        else:
            right = self.K @ self.extr[:, 0]
            horizontal = right[:2] - right[2]*center
            roll = math.atan2(horizontal[1], horizontal[0])
        return area, visible, center, roll

    def propose(self, j, geometry, meta, sprite):
        if geometry is None:
            return None
        area, visible, center, roll = geometry
        h, w = sprite.shape[:2]
        scale = math.sqrt(area/meta["pixels"])
        half = math.ceil(math.hypot(h, w)*scale/2) + 3
        left, top = np.floor(center).astype(np.int32) - half
        u, v = max(0, left), max(0, top)
        width = min(W, left+2*half+2)-u
        height = min(H, top+2*half+2)-v
        if min(width, height) <= 0:
            return False
        region = np.s_[v:v+height, u:u+width]
        origin = ((w-1)/2, (h-1)/2)
        affine = cv2.getRotationMatrix2D(origin, -math.degrees(roll), scale)
        affine[:, 2] += center - [u, v] - origin
        factor = 3 if scale < .8 else 1
        affine *= factor
        affine[:, 2] += (factor-1)*.5
        layer = cv2.warpAffine(sprite, affine, (width*factor, height*factor), flags=cv2.INTER_LINEAR)
        if factor > 1:
            layer = cv2.resize(layer, (width, height), interpolation=cv2.INTER_AREA)
        # Never occlude actors, unpainted pixels or another visible solid.
        owner = self.front[region]
        allowed = self.allowed[region] & ((owner == -1) | (owner == j))
        layer[~allowed] = 0
        alpha = layer[..., 3]
        drawn = float(alpha.sum())
        if (drawn < max(.68*visible, .5*area) or drawn > 1.32*visible
                or np.any(self.taken[region] & (alpha > 0))):
            return False
        return region, layer

    def add(self, j, overlay):
        self.hide.add(j)
        if overlay is not None:
            region, layer = overlay
            self.taken[region] |= layer[..., 3] > 0
            self.overlays.append(overlay)

    def paint(self, image):
        for region, layer in self.overlays:
            base = image[region]
            # Premultiplied alpha. V3 will apply its original LUT and ramp once.
            base[:] = np.clip(np.rint(base*(1-layer[..., 3:]) + layer[..., :3]), 0, 255)


def _select(scene, views, donors, rng):
    plausible = []
    for j, item in enumerate(scene.solids):
        geometry = [view.geometry(j, item) for view in views]
        if any(g is False for g in geometry):
            continue
        areas = [g[1] if g is not None else 0 for g in geometry]
        if not 300 <= max(areas) <= 14000:
            continue
        # Prefer visibility across cameras while varying position and scale.
        score = sum(min(n, 2000) for n in areas) * rng.uniform(.7, 1.3)
        plausible.append((score, j, geometry))
    plausible.sort(key=lambda p: p[0], reverse=True)
    sources = []
    for meta, sprite in donors:
        for _, j, geometry in plausible:
            if j in views[0].hide:
                continue
            overlays = [view.propose(j, g, meta, sprite) for view, g in zip(views, geometry)]
            if any(p is False for p in overlays):
                continue
            for view, overlay in zip(views, overlays):
                view.add(j, overlay)
            info = {k: meta[k] for k in ("key", "kind", "task", "episode")}
            sources.append(dict(info, solid=j))
            break
        if len(sources) == 2:
            break
    return sources


def load_d1_sample(root, row, variant, background, aug_epoch, slot, bank_path):
    """Same targets and dynamic V3 scene as frames.load_sample, plus D1 audit data."""
    if row["split"] != "train" or variant not in (1, 2, 3) or slot % 4 != 3:
        raise ValueError("D1 needs a scheduled augmented Clean training slot")
    with np.load(Path(root)/row["file"], allow_pickle=False) as frame:
        clean = np.stack([decode_rgb(frame[c]) for c in VIEWS])
        labels, K, extr, state = (frame[k] for k in ("labels", "K", "extrinsic", "state"))
    scene = scene_for(row["scene_seed"], row["split"], variant, tuple(row["target_xy"]),
                      tuple(map(tuple, row["wrist_xy"])), str(background or ""), "v3", int(aug_epoch))
    rng = np.random.default_rng([20261224, slot, row["scene_seed"], variant, int(aug_epoch)])
    cameras = [_View(scene, *args) for args in zip(labels, K, extr)]
    sources = _select(scene, cameras, _donors(row, bank_path, rng), rng)
    views = np.stack([scene.render(*args)[0] for args in zip(clean, labels, K, extr, cameras)])
    obj, robot = entity_grids(labels)
    return {"clean": clean, "views": views, "foreground": np.clip(obj + robot, 0, 1),
            "entities": np.stack((obj, robot)), "state": state, "instruction": row["instruction"],
            "d1_count": len(sources), "d1_sources": sources}
