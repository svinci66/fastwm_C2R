"""Audit the actual D1 slots of the first 100 global training batches, before optimization."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
import json
import multiprocessing
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw


def _plan(root, background, bank_path):
    from d1_stream import BalancedBatches, CleanStream

    data = CleanStream(root, background, aug_profile="v3", bank_path=bank_path)
    sampler = BalancedBatches(data.indices, 64, 0, 8, 17, 0, 100, dynamic_aug=True)
    jobs = []
    # Enumerate positions before the permutation across ranks. This is the
    # complete set of D1 slots seen by all eight ranks, not rank zero alone.
    for slot in range(3, 100 * 64, 4):
        index, variant, epoch, position = sampler.item(slot)
        row = data.rows[index]
        if position != slot or variant not in (1, 2, 3) or row["split"] != "train":
            raise ValueError(f"Invalid D1 slot {slot}")
        jobs.append((row, variant, epoch, slot))
    if {row["task"] for row, *_ in jobs} != set(data.tasks):
        raise ValueError("Quality sample does not cover every training task")
    return jobs


def _pair(job, root, background, bank_path):
    from d1_augment import load_d1_sample
    from data_tools.frames import load_sample

    row, variant, epoch, slot = job
    begin = time.monotonic()
    sample = load_d1_sample(root, row, variant, background, epoch, slot, bank_path)
    elapsed = 1000 * (time.monotonic() - begin)
    base = load_sample(root, row, variant, background, "v3", epoch)
    for key in ("clean", "entities", "foreground", "state", "instruction"):
        if not np.array_equal(sample[key], base[key]):
            raise ValueError(f"D1 changed {key} at slot {slot}")
    with np.load(root / row["file"], allow_pickle=False) as frame:
        labels = frame["labels"]
    views = sample["views"]
    if views.shape != base["views"].shape or views.dtype != np.uint8:
        raise ValueError(f"Invalid RGB at slot {slot}")
    diff = np.abs(views.astype(np.int16) - base["views"]).astype(np.uint8)
    changed = np.any(diff != 0, axis=-1)
    if np.any(changed & (labels >= 3)):
        raise ValueError(f"D1 altered task or robot pixels at slot {slot}")
    sources = sample["d1_sources"]
    if (sample["d1_count"] != len(sources) or len(sources) > 2
            or bool(sources) != bool(changed.any())):
        raise ValueError(f"Inconsistent D1 replacement at slot {slot}")
    info = dict(slot=slot, sources=sources, ms=elapsed,
                changed=changed.sum(axis=(1, 2)).tolist(), protected=int((labels >= 3).sum()),
                rgb_rms=float(np.sqrt(np.mean(diff[changed].astype(np.float64)**2))) if sources else 0.)
    return info, (base["clean"], base["views"], views, diff)


def _measure(job, root, background, bank_path):
    row = job[0]
    if hashlib.sha256((root / row["file"]).read_bytes()).hexdigest() != row["file_sha256"]:
        raise ValueError("Unmatched Clean file " + row["file"])
    return _pair(job, root, background, bank_path)[0]


def _sheet(job, root, background, bank_path, directory):
    row, variant, epoch, slot = job
    info, images = _pair(job, root, background, bank_path)
    control, plain = _pair(job, root, None, bank_path)
    if info["sources"] != control["sources"]:
        raise ValueError(f"Texture source changed donor selection at slot {slot}")
    images += plain[1:3]
    captions = ["Clean", "V3", "D1", "Absolute RGB difference", "V3 without external textures",
                "D1 without external textures"]
    name = row["task"]
    canvas = Image.new("RGB", (960, 24 + 260 * len(images)), "#18191d")
    draw = ImageDraw.Draw(canvas)
    draw.text((6, 4), f"{name}  slot {slot}  variant {variant}  epoch {epoch}  |  head / left / right")
    for i, (caption, views) in enumerate(zip(captions, images, strict=True)):
        y = 24 + i * 260
        draw.text((6, y), caption)
        canvas.paste(Image.fromarray(np.concatenate(views, axis=1)), (0, y + 20))
    path = directory / f"{name}.png"
    canvas.save(path, compress_level=2)
    return dict(file="quality/" + path.name, frame=row["file"], slot=slot, sources=info["sources"],
                no_texture_changed_px=control["changed"], sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def _summary(rows):
    counts = Counter(len(r["sources"]) for r in rows)
    changed = np.array([r["changed"] for r in rows])
    return dict(slots=len(rows), fallback=counts[0], one=counts[1], two=counts[2],
                coverage=(len(rows)-counts[0])/len(rows),
                donors=dict(Counter(d["kind"] for r in rows for d in r["sources"])),
                protected_px=sum(r["protected"] for r in rows), foreground_changed_px=0,
                changed_px_by_camera=changed.sum(0).tolist(),
                changed_px_p05_p50_p95=np.percentile(changed.sum(1), [5, 50, 95]).tolist(),
                changed_rgb_rms_p05_p50_p95=np.percentile([r["rgb_rms"] for r in rows], [5, 50, 95]).tolist())


def _worker_init():
    import cv2
    cv2.setNumThreads(1)


def check(root, background, bank_path, out):
    """Return JSON-ready statistics. No Random, held-out or simulation outcomes are used."""
    root, bank_path = Path(root), Path(bank_path)
    jobs = _plan(root, background, bank_path)
    with np.load(bank_path, allow_pickle=False) as bank:
        metadata = json.loads(bank["metadata"].item())
    if metadata["manifest_sha256"] != hashlib.sha256((root / "manifest.jsonl").read_bytes()).hexdigest():
        raise ValueError("D1 bank does not match the training manifest")
    eligible = {m["key"]: m for m in metadata["items"] if m["split"] == "train" and not m["reserved"]}
    per_task, examples = defaultdict(list), {}
    args = dict(root=root, background=background, bank_path=bank_path)
    start = time.monotonic()
    with ProcessPoolExecutor(8, mp_context=multiprocessing.get_context("spawn"), initializer=_worker_init) as pool:
        rows = []
        results = pool.map(partial(_measure, **args), jobs, chunksize=4)
        for job, info in zip(jobs, results, strict=True):
            name = job[0]["task"]
            for donor in info["sources"]:
                source = eligible.get(donor["key"])
                if (not source or source["task"] == name
                        or any(source[k] != donor[k] for k in ("task", "episode", "kind"))):
                    raise ValueError(f"Invalid donor at slot {info['slot']}")
                examples.setdefault(name, job)
            rows.append(info)
            per_task[name].append(info)
            if len(rows) % 200 == 0:
                print(f"[D1] paired render checks {len(rows)}/{len(jobs)}", flush=True)
        seconds = time.monotonic() - start
        overall = _summary(rows)
        missing = sorted(set(per_task) - set(examples))
        print(f"[D1] paired audit {overall}, {seconds:.1f}s", flush=True)
        if missing or overall["coverage"] < .95:
            raise ValueError(f"D1 requires >=95% overall coverage and every task represented. Missing {missing}")
        directory = Path(out) / "quality"
        directory.mkdir(exist_ok=True)
        sheets = pool.map(partial(_sheet, **args, directory=directory), examples.values())
        gallery = dict(zip(examples, sheets, strict=True))
    return dict(global_batches=100, workers=8, paired_check_seconds=seconds,
                checked_pairs_per_second=len(rows)/seconds,
                d1_ms_p05_p50_p95=np.percentile([r["ms"] for r in rows], [5, 50, 95]).tolist(),
                overall=overall, tasks={k: _summary(v) for k, v in per_task.items()}, examples=gallery)
