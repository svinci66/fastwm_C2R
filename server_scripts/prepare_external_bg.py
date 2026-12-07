#!/usr/bin/env python3
"""Build a fast, curated, RoboTwin-independent natural texture/image bank for --external_bg_dir.

Reads read-only from shared RoboCasa365 texture zips and/or COCO images, filters out
PBR non-color maps (normal/roughness/metallic/etc.), verifies RGB readability, and
writes ~1,500-2,000 compact JPEG/PNG files under $WORK_DIR/assets/external_bg/.
"""
from __future__ import annotations

from io import BytesIO
import json
import os
from pathlib import Path
import random
import sys
import zipfile

from PIL import Image

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
BAD_PBR_TOKENS = (
    "normal", "rough", "metal", "disp", "bump", "height", "spec",
    "gloss", "opacity", "alpha", "mask", "ao", "ambient", "orm", "arm",
    "depth", "emissive", "reflection", "preview", "thumb",
)


def detect_share_root() -> Path:
    env_val = os.environ.get("SHARE_ROOT", "").strip()
    if env_val:
        return Path(env_val)
    base = Path("/data/share")
    if base.is_dir():
        for child in sorted(base.iterdir()):
            if (child / "users" / "sj").is_dir():
                return child
    raise SystemExit("Cannot detect SHARE_ROOT")


def is_color_texture_name(name: str) -> bool:
    low = name.lower()
    if "__macosx" in low or Path(low).name.startswith("."):
        return False
    if Path(low).suffix not in IMAGE_EXTS:
        return False
    stem = Path(low).stem
    return not any(tok in stem for tok in BAD_PBR_TOKENS)


def save_verified_rgb(raw_bytes: bytes, dest: Path, min_side: int = 128, max_side: int = 512) -> bool:
    try:
        with Image.open(BytesIO(raw_bytes)) as im:
            w, h = im.size
            if min(w, h) < min_side:
                return False
            rgb = im.convert("RGB")
            if max(w, h) > max_side:
                rgb.thumbnail((max_side, max_side), Image.Resampling.BILINEAR)
            dest.parent.mkdir(parents=True, exist_ok=True)
            rgb.save(dest, format="JPEG", quality=90)
        return True
    except Exception:
        return False


def main() -> int:
    root = detect_share_root()
    work = Path(os.environ.get("WORK_DIR", str(root / "users/sj/vlm_wam_50task"))).resolve()
    out_dir = Path(os.environ.get("EXTERNAL_BG_DIR", str(work / "assets/external_bg"))).resolve()
    ready = out_dir / ".ready"
    if ready.is_file():
        n = sum(1 for p in out_dir.rglob("*.jpg"))
        if n >= 200:
            print(f"[bg] curated external_bg already ready: {out_dir} ({n} images)")
            return 0

    rng = random.Random(17)
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = {"robocasa_textures": 0, "robocasa_gen": 0, "coco": 0}
    sources_used = []

    # 1. RoboCasa365 tabletop/material textures (read-only zip extraction, diffuse/color only)
    rc_dir = root / "datasets/open_data/robocasa365_assets"
    for key, zname, limit in (
        ("robocasa_textures", "textures.zip", 800),
        ("robocasa_gen", "generative_textures.zip", 400),
    ):
        zp = rc_dir / zname
        if not zp.is_file():
            continue
        try:
            with zipfile.ZipFile(zp) as zf:
                cands = [n for n in sorted(zf.namelist()) if is_color_texture_name(n)]
                rng.shuffle(cands)
                saved = 0
                for name in cands:
                    if saved >= limit:
                        break
                    if save_verified_rgb(zf.read(name), out_dir / key / f"{key}_{saved:04d}.jpg"):
                        saved += 1
                counts[key] = saved
                if saved:
                    sources_used.append(str(zp))
                print(f"[bg] {zname}: {len(cands)} color candidates -> saved {saved} JPEGs", flush=True)
        except Exception as exc:
            print(f"[bg] warning: skipped {zp} ({exc})", flush=True)

    # 2. COCO natural cluttered images (deterministic sample of up to 1,000 images)
    coco_dir = root / "datasets/nyu-visionx/Cambrian-10M/coco"
    if coco_dir.is_dir():
        cands = []
        # Fast bounded scan (stop once we collect 15,000 candidates to avoid scanning 100k+ files on NFS)
        for dirpath, _, filenames in os.walk(coco_dir):
            for fn in filenames:
                if Path(fn).suffix.lower() in IMAGE_EXTS:
                    cands.append(Path(dirpath) / fn)
                    if len(cands) >= 15000:
                        break
            if len(cands) >= 15000:
                break
        cands.sort()
        rng.shuffle(cands)
        saved = 0
        for p in cands:
            if saved >= 1000:
                break
            try:
                if save_verified_rgb(p.read_bytes(), out_dir / "coco" / f"coco_{saved:04d}.jpg"):
                    saved += 1
            except Exception:
                continue
        counts["coco"] = saved
        if saved:
            sources_used.append(str(coco_dir))
        print(f"[bg] coco: scanned {len(cands)} candidates -> saved {saved} JPEGs", flush=True)

    total = sum(counts.values())
    meta = {"total": total, "counts": counts, "sources": sources_used, "seed": 17}
    (out_dir / "provenance.json").write_text(json.dumps(meta, indent=2) + "\n")
    if total < 200:
        raise SystemExit(f"[bg] ERROR: only collected {total} valid natural images (< 200). Check dataset paths.")
    ready.write_text(json.dumps(meta) + "\n")
    print(f"[bg] READY: {out_dir} ({total} curated natural textures & images)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
