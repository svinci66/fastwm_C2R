#!/usr/bin/env python3
"""Download and verify RoboTwin 50-task Clean demos and FastWAM leaderboard ckpt.

All writes stay strictly under WORK_DIR ($SHARE_ROOT/users/sj/vlm_wam_50task).
Shared directories are strictly read-only. Uses only Python stdlib + curl + tar.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile


def detect_share_root() -> Path | None:
    env_val = os.environ.get("SHARE_ROOT", "").strip()
    if env_val:
        return Path(env_val)
    base = Path("/data/share")
    if base.is_dir():
        for child in sorted(base.iterdir()):
            if (child / "users" / "sj").is_dir():
                return child
    return None


SHARE_ROOT = detect_share_root()
_default_work = (
    str(SHARE_ROOT / "users/sj/vlm_wam_50task")
    if SHARE_ROOT is not None
    else str(Path.cwd() / "vlm_wam_50task_work")
)
WORK_DIR = Path(os.environ.get("WORK_DIR", _default_work)).resolve()
SHARED_ZIPS = (
    SHARE_ROOT / "datasets/open_data/robotwin/RoboTwin2.0/dataset"
    if SHARE_ROOT is not None
    else None
)
RAW_DIR = WORK_DIR / "assets/_hf_raw"
CLEAN_DIR = WORK_DIR / "assets/clean"
CKPT_DIR = WORK_DIR / "assets/robotwin_leaderboard_fastwam"

HF_ENDPOINT = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
HF_TOKEN = os.environ.get("HF_TOKEN", "").strip()
WORKERS = max(1, int(os.environ.get("WORKERS", "4")))
DO_CLEAN = os.environ.get("DOWNLOAD_CLEAN", "1") == "1"
DO_CKPT = os.environ.get("DOWNLOAD_CKPT", "1") == "1"
REPO_BASE = f"{HF_ENDPOINT}/datasets/TianxingChen/RoboTwin2.0/resolve/main"

TASKS = [
    "adjust_bottle", "beat_block_hammer", "blocks_ranking_rgb", "blocks_ranking_size",
    "click_alarmclock", "click_bell", "dump_bin_bigbin", "grab_roller",
    "handover_block", "handover_mic", "hanging_mug", "lift_pot",
    "move_can_pot", "move_pillbottle_pad", "move_playingcard_away", "move_stapler_pad",
    "open_laptop", "open_microwave", "pick_diverse_bottles", "pick_dual_bottles",
    "place_a2b_left", "place_a2b_right", "place_bread_basket", "place_bread_skillet",
    "place_burger_fries", "place_can_basket", "place_cans_plasticbox", "place_container_plate",
    "place_dual_shoes", "place_empty_cup", "place_fan", "place_mouse_pad",
    "place_object_basket", "place_object_scale", "place_object_stand", "place_phone_stand",
    "place_shoe", "press_stapler", "put_bottles_dustbin", "put_object_cabinet",
    "rotate_qrcode", "scan_object", "shake_bottle_horizontally", "shake_bottle",
    "stack_blocks_three", "stack_blocks_two", "stack_bowls_three", "stack_bowls_two",
    "stamp_seal", "turn_switch",
]

CKPT_ARCHIVE = "RoboTwin-cotrain-aloha_agilex-joint-0.tar.gz"
CKPT_URL = f"{REPO_BASE}/cotrain_ckpt/FastWAM/{CKPT_ARCHIVE}"
CKPT_ARCHIVE_BYTES = 9653224747
CKPT_ARCHIVE_SHA = "18a9a92e9590fd8e8e4f4000ebd4885fa6cbb56dc2ea2e18579178886122ec73"
CKPT_FILES = {
    "step_136320.pt": (12041813369, "f2377831e5a39a715543df0e3bfd73b748e8264c4cb78b3e787659f14f77e1bc"),
    "dataset_stats.json": (88715, "7a02c46cfc8c5e746c0afbe41fca73f723eda34cbc083f8ca54f76d8f7468095"),
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def task_dir_ok(task: str) -> bool:
    d = CLEAN_DIR / task / "aloha-agilex_clean_50"
    return (
        (d / "seed.txt").is_file()
        and (d / "scene_info.json").is_file()
        and len(list((d / "data").glob("episode*.hdf5"))) == 50
        and len(list((d / "_traj_data").glob("episode*.pkl"))) == 50
        and len(list((d / "instructions").glob("episode*.json"))) == 50
    )


def zip_looks_complete(zpath: Path) -> bool:
    try:
        with zipfile.ZipFile(zpath) as zf:
            names = zf.namelist()
            h5 = sum(1 for n in names if n.endswith(".hdf5") and "/data/" in f"/{n}")
            return h5 >= 50 and any(n.endswith("scene_info.json") for n in names)
    except zipfile.BadZipFile:
        return False


def extract_clean_zip(zpath: Path, task: str) -> None:
    with zipfile.ZipFile(zpath) as zf:
        names = [n.lstrip("./") for n in zf.namelist() if not n.startswith("__MACOSX/") and n.lstrip("./")]
        top = names[0].split("/", 1)[0] if names else ""
        if top == task:
            dest = CLEAN_DIR
        elif top == "aloha-agilex_clean_50":
            dest = CLEAN_DIR / task
        else:
            dest = CLEAN_DIR / task / "aloha-agilex_clean_50"
        dest.mkdir(parents=True, exist_ok=True)
        zf.extractall(dest)


def curl_download(url: str, dest: Path, expected_bytes: int | None = None, check_zip: bool = False) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file():
        if expected_bytes is not None and dest.stat().st_size == expected_bytes:
            return dest
        if check_zip and zip_looks_complete(dest):
            return dest
        dest.unlink()

    part = Path(str(dest) + ".part")
    for attempt in range(1, 4):
        if expected_bytes is not None and part.is_file():
            sz = part.stat().st_size
            if sz == expected_bytes:
                part.replace(dest)
                return dest
            if sz > expected_bytes:
                part.unlink()
        elif check_zip and part.is_file() and zip_looks_complete(part):
            part.replace(dest)
            return dest

        cmd = [
            "curl", "-fSL", "-sS", "-C", "-",
            "--retry", "5", "--retry-delay", "5",
            "--connect-timeout", "20", "--speed-limit", "10240", "--speed-time", "90",
            "-o", str(part),
        ]
        if HF_TOKEN:
            cmd += ["-H", f"Authorization: Bearer {HF_TOKEN}"]
        cmd.append(url)
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0:
            if expected_bytes is not None and part.stat().st_size != expected_bytes:
                log(f"size mismatch for {dest.name}: got {part.stat().st_size}, retrying ({attempt}/3)")
                part.unlink(missing_ok=True)
                continue
            if check_zip and not zip_looks_complete(part):
                log(f"invalid zip {dest.name}, retrying ({attempt}/3)")
                part.unlink(missing_ok=True)
                continue
            part.replace(dest)
            return dest
        if check_zip and part.is_file() and zip_looks_complete(part):
            part.replace(dest)
            return dest
        if res.returncode in (22, 33) and part.is_file():
            part.unlink(missing_ok=True)
        log(f"curl failed ({res.returncode}) for {dest.name} attempt {attempt}/3: {res.stderr.strip()[:160]}")
        time.sleep(3 * attempt)
    raise RuntimeError(f"Failed to download {url}")


def prepare_one_task(task: str) -> tuple[str, str]:
    if task_dir_ok(task):
        return task, "already_ok"
    if SHARED_ZIPS is not None:
        shared = SHARED_ZIPS / task / "aloha-agilex_clean_50.zip"
        if shared.is_file() and zip_looks_complete(shared):
            try:
                log(f"[reuse] {task} <- {shared}")
                extract_clean_zip(shared, task)
                if task_dir_ok(task):
                    return task, "reused_shared"
            except Exception as exc:
                log(f"[reuse] {task} shared zip failed ({exc}), will download fresh copy")
    url = f"{REPO_BASE}/dataset/{task}/aloha-agilex_clean_50.zip"
    zpath = RAW_DIR / "dataset" / task / "aloha-agilex_clean_50.zip"
    t0 = time.time()
    log(f"[dl]    {task} starting ...")
    curl_download(url, zpath, check_zip=True)
    mb = zpath.stat().st_size / (1024 * 1024)
    log(f"[unzip] {task} ({mb:.1f} MiB, {time.time() - t0:.1f}s)")
    extract_clean_zip(zpath, task)
    if not task_dir_ok(task):
        raise RuntimeError(f"{task}: extracted directory incomplete")
    return task, "downloaded"


def ckpt_ready() -> bool:
    for name, (nbytes, sha) in CKPT_FILES.items():
        p = CKPT_DIR / name
        if not p.is_file() or p.stat().st_size != nbytes or sha256_file(p) != sha:
            return False
    return True


def prepare_ckpt() -> str:
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    if all((CKPT_DIR / n).is_file() and (CKPT_DIR / n).stat().st_size == sz for n, (sz, _) in CKPT_FILES.items()):
        log("[ckpt] files present, verifying SHA-256 ...")
        if ckpt_ready():
            log("[ckpt] SHA-256 verified OK")
            return "already_ok"
    tar_path = RAW_DIR / CKPT_ARCHIVE
    log(f"[ckpt] downloading {CKPT_ARCHIVE} (9.0 GiB) ...")
    curl_download(CKPT_URL, tar_path, expected_bytes=CKPT_ARCHIVE_BYTES)
    log("[ckpt] verifying archive SHA-256 ...")
    got = sha256_file(tar_path)
    if got != CKPT_ARCHIVE_SHA:
        tar_path.unlink(missing_ok=True)
        raise RuntimeError(f"Archive SHA-256 mismatch: {got}")
    tmp_dir = CKPT_DIR / "_extract"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    log("[ckpt] extracting tarball ...")
    subprocess.run(["tar", "-xzf", str(tar_path), "-C", str(tmp_dir)], check=True)
    for name in ("step_136320.pt", "dataset_stats.json", "config.yaml"):
        hits = list(tmp_dir.rglob(name))
        if hits:
            hits[0].replace(CKPT_DIR / name)
    shutil.rmtree(tmp_dir, ignore_errors=True)
    if not ckpt_ready():
        raise RuntimeError("Extracted ckpt files failed size/SHA-256 check")
    log("[ckpt] extracted and SHA-256 verified OK")
    return "downloaded"


def main() -> int:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    log(f"SHARE_ROOT={SHARE_ROOT} | WORK_DIR={WORK_DIR} | HF_ENDPOINT={HF_ENDPOINT} | WORKERS={WORKERS}")
    status = {"work_dir": str(WORK_DIR), "clean": {}, "clean_failed": {}, "ckpt": "skipped"}

    if DO_CLEAN:
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            futs = {pool.submit(prepare_one_task, t): t for t in TASKS}
            done = 0
            for fut in as_completed(futs):
                t = futs[fut]
                done += 1
                try:
                    _, state = fut.result()
                    status["clean"][t] = state
                    log(f"[clean {done:02d}/50] {t}: {state}")
                except Exception as exc:
                    status["clean_failed"][t] = str(exc)
                    log(f"[clean {done:02d}/50] {t}: FAILED ({exc})")

    if DO_CKPT:
        try:
            status["ckpt"] = prepare_ckpt()
        except Exception as exc:
            status["ckpt"] = f"FAILED: {exc}"
            log(f"[ckpt] FAILED: {exc}")

    ok_cnt = len(status["clean"])
    fail_cnt = len(status["clean_failed"])
    (WORK_DIR / "download_status.json").write_text(json.dumps(status, indent=2, ensure_ascii=False) + "\n")
    log(f"DONE | clean_ok={ok_cnt}/50 clean_failed={fail_cnt} | ckpt={status['ckpt']}")
    return 0 if (fail_cnt == 0 and (not DO_CKPT or not str(status["ckpt"]).startswith("FAILED"))) else 1


if __name__ == "__main__":
    sys.exit(main())
