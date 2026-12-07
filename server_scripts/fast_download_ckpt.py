#!/usr/bin/env python3
"""8-chunk parallel HTTP Range downloader for FastWAM step_136320.pt archive.

All writes stay strictly inside WORK_DIR ($SHARE_ROOT/users/sj/vlm_wam_50task).
Verifies exact archive SHA-256 and extracted file SHA-256s.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

CKPT_ARCHIVE = "RoboTwin-cotrain-aloha_agilex-joint-0.tar.gz"
CKPT_BYTES = 9653224747
CKPT_SHA = "18a9a92e9590fd8e8e4f4000ebd4885fa6cbb56dc2ea2e18579178886122ec73"
CKPT_FILES = {
    "step_136320.pt": (12041813369, "f2377831e5a39a715543df0e3bfd73b748e8264c4cb78b3e787659f14f77e1bc"),
    "dataset_stats.json": (88715, "7a02c46cfc8c5e746c0afbe41fca73f723eda34cbc083f8ca54f76d8f7468095"),
}


def detect_share_root() -> Path:
    env_val = os.environ.get("SHARE_ROOT", "").strip()
    if env_val:
        return Path(env_val)
    base = Path("/data/share")
    if base.is_dir():
        for child in sorted(base.iterdir()):
            if (child / "users" / "sj").is_dir():
                return child
    raise SystemExit("Cannot detect SHARE_ROOT; pass SHARE_ROOT=/path/to/share")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_chunk(idx: int, start: int, end: int, url: str, part: Path, token: str) -> int:
    expected = end - start + 1
    for attempt in range(1, 6):
        cur = part.stat().st_size if part.is_file() else 0
        if cur == expected:
            return expected
        if cur > expected:
            part.unlink()
            cur = 0
        r_start = start + cur
        tmp = Path(str(part) + ".frag")
        cmd = [
            "curl", "-fSL", "-sS",
            "-r", f"{r_start}-{end}",
            "--retry", "5", "--retry-delay", "3",
            "--connect-timeout", "20", "--speed-limit", "10240", "--speed-time", "90",
            "-o", str(tmp),
        ]
        if token:
            cmd += ["-H", f"Authorization: Bearer {token}"]
        cmd.append(url)
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0 and tmp.is_file():
            got = tmp.stat().st_size
            if cur == 0 and got == expected:
                tmp.replace(part)
                log(f"[chunk {idx}] done ({expected / 1e6:.1f} MB)")
                return expected
            if cur > 0 and cur + got == expected:
                with part.open("ab") as out, tmp.open("rb") as src:
                    shutil.copyfileobj(src, out, length=8 * 1024 * 1024)
                tmp.unlink(missing_ok=True)
                log(f"[chunk {idx}] resumed & done ({expected / 1e6:.1f} MB)")
                return expected
            if got > 0 and cur + got < expected:
                with part.open("ab") as out, tmp.open("rb") as src:
                    shutil.copyfileobj(src, out, length=8 * 1024 * 1024)
                tmp.unlink(missing_ok=True)
                log(f"[chunk {idx}] partial {(cur + got) / 1e6:.1f}/{expected / 1e6:.1f} MB, continuing ...")
                continue
        tmp.unlink(missing_ok=True)
        log(f"[chunk {idx}] retry {attempt}/5 failed ({res.returncode}): {res.stderr.strip()[:120]}")
        time.sleep(3 * attempt)
    raise RuntimeError(f"chunk {idx} failed after retries")


def main() -> int:
    root = detect_share_root()
    work = Path(os.environ.get("WORK_DIR", str(root / "users/sj/vlm_wam_50task"))).resolve()
    raw = work / "assets/_hf_raw"
    ckpt_dir = work / "assets/robotwin_leaderboard_fastwam"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    raw.mkdir(parents=True, exist_ok=True)

    if all((ckpt_dir / n).is_file() and (ckpt_dir / n).stat().st_size == sz for n, (sz, _) in CKPT_FILES.items()):
        if all(sha256_file(ckpt_dir / n) == sha for n, (_, sha) in CKPT_FILES.items()):
            log("ckpt already extracted and SHA-256 verified OK")
            return 0

    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    token = os.environ.get("HF_TOKEN", "").strip()
    n_chunks = max(2, int(os.environ.get("CHUNKS", "8")))
    url = f"{endpoint}/datasets/TianxingChen/RoboTwin2.0/resolve/main/cotrain_ckpt/FastWAM/{CKPT_ARCHIVE}"
    tar_path = raw / CKPT_ARCHIVE

    if not (tar_path.is_file() and tar_path.stat().st_size == CKPT_BYTES):
        parts_dir = raw / "ckpt_parts"
        parts_dir.mkdir(parents=True, exist_ok=True)

        # If a single-stream .part exists from earlier download, seed chunk 0..k from it!
        legacy_part = Path(str(tar_path) + ".part")
        chunk_size = (CKPT_BYTES + n_chunks - 1) // n_chunks
        ranges = []
        for i in range(n_chunks):
            s = i * chunk_size
            e = min(CKPT_BYTES - 1, (i + 1) * chunk_size - 1)
            ranges.append((i, s, e, parts_dir / f"part_{i:02d}"))

        if legacy_part.is_file() and legacy_part.stat().st_size >= chunk_size:
            lsz = legacy_part.stat().st_size
            log(f"Reusing {lsz / 1e9:.2f} GB from earlier single-stream download ...")
            with legacy_part.open("rb") as src:
                for i, s, e, p in ranges:
                    need = e - s + 1
                    if p.is_file() and p.stat().st_size == need:
                        continue
                    if s < lsz:
                        avail = min(need, lsz - s)
                        src.seek(s)
                        with p.open("wb") as out:
                            rem = avail
                            while rem > 0:
                                buf = src.read(min(8 * 1024 * 1024, rem))
                                if not buf:
                                    break
                                out.write(buf)
                                rem -= len(buf)
                        log(f"  seeded chunk {i}: {avail / 1e6:.1f}/{need / 1e6:.1f} MB")
            legacy_part.unlink(missing_ok=True)

        t0 = time.time()
        log(f"Starting {n_chunks}-chunk parallel download ({CKPT_BYTES / 1e9:.2f} GB) from {endpoint} ...")
        with ThreadPoolExecutor(max_workers=n_chunks) as pool:
            futs = [pool.submit(download_chunk, i, s, e, url, p, token) for i, s, e, p in ranges]
            for fut in as_completed(futs):
                fut.result()

        log(f"All {n_chunks} chunks finished in {time.time() - t0:.1f}s. Assembling & hashing ...")
        h = hashlib.sha256()
        tmp_tar = Path(str(tar_path) + ".assembling")
        with tmp_tar.open("wb") as out:
            for _, _, _, p in ranges:
                with p.open("rb") as src:
                    for buf in iter(lambda: src.read(8 * 1024 * 1024), b""):
                        out.write(buf)
                        h.update(buf)
        got = h.hexdigest()
        if got != CKPT_SHA:
            tmp_tar.unlink(missing_ok=True)
            raise RuntimeError(f"Archive SHA-256 mismatch: {got}")
        tmp_tar.replace(tar_path)
        shutil.rmtree(parts_dir, ignore_errors=True)
        log("Archive assembled & SHA-256 verified OK!")
    else:
        log("Archive already present, verifying SHA-256 ...")
        if sha256_file(tar_path) != CKPT_SHA:
            tar_path.unlink()
            raise RuntimeError("Existing archive SHA-256 mismatch; rerun script.")

    tmp_ext = ckpt_dir / "_extract"
    shutil.rmtree(tmp_ext, ignore_errors=True)
    tmp_ext.mkdir(parents=True, exist_ok=True)
    log("Extracting tarball ...")
    subprocess.run(["tar", "-xzf", str(tar_path), "-C", str(tmp_ext)], check=True)
    for name in ("step_136320.pt", "dataset_stats.json", "config.yaml"):
        hits = list(tmp_ext.rglob(name))
        if hits:
            hits[0].replace(ckpt_dir / name)
    shutil.rmtree(tmp_ext, ignore_errors=True)

    for name, (sz, sha) in CKPT_FILES.items():
        p = ckpt_dir / name
        if not p.is_file() or p.stat().st_size != sz or sha256_file(p) != sha:
            raise RuntimeError(f"Extracted file failed verification: {name}")
    log("CKPT_READY: step_136320.pt & dataset_stats.json verified OK!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
