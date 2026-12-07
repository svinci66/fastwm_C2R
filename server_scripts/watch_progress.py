#!/usr/bin/env python3
"""Live terminal progress bar & ETA dashboard for CPU preparation tasks.

Ctrl+C exits the viewer only; background downloads and env builds keep running.
"""
from __future__ import annotations

from collections import deque
import os
from pathlib import Path
import subprocess
import sys
import time

CKPT_BYTES = 9653224747
STEP_PT_BYTES = 12041813369
N_CHUNKS = 8
CHUNK_SIZE = (CKPT_BYTES + N_CHUNKS - 1) // N_CHUNKS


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


def pid_alive(pid_file: Path) -> bool:
    if not pid_file.is_file():
        return False
    pid = pid_file.read_text().strip()
    if not pid.isdigit():
        return False
    return subprocess.run(["kill", "-0", pid], stderr=subprocess.DEVNULL).returncode == 0


def bar(frac: float, width: int = 24) -> str:
    frac = max(0.0, min(1.0, frac))
    fill = int(round(frac * width))
    return "[" + "#" * fill + "-" * (width - fill) + "]"


def fmt_eta(seconds: float | None) -> str:
    if seconds is None or seconds < 0 or seconds > 86400:
        return "计算中..."
    s = int(round(seconds))
    m, sec = divmod(s, 60)
    h, m = divmod(m, 60)
    if h:
        return f"{h}h {m:02d}m {sec:02d}s"
    return f"{m:02d}m {sec:02d}s"


def count_clean_ok(clean_dir: Path) -> int:
    if not clean_dir.is_dir():
        return 0
    return sum(
        1
        for t in clean_dir.iterdir()
        if (t / "aloha-agilex_clean_50/scene_info.json").is_file()
        and len(list((t / "aloha-agilex_clean_50/data").glob("episode*.hdf5"))) == 50
    )


def ckpt_state(work: Path) -> tuple[str, float, int, int, list[int]]:
    ckpt_dir = work / "assets/robotwin_leaderboard_fastwam"
    raw = work / "assets/_hf_raw"
    pt = ckpt_dir / "step_136320.pt"
    stats = ckpt_dir / "dataset_stats.json"
    if pt.is_file() and pt.stat().st_size == STEP_PT_BYTES and stats.is_file():
        return "DONE", 1.0, CKPT_BYTES, CKPT_BYTES, [100] * N_CHUNKS

    ext_dir = ckpt_dir / "_extract"
    if ext_dir.is_dir():
        cur = sum(p.stat().st_size for p in ext_dir.rglob("*") if p.is_file())
        return "EXTRACTING", min(0.99, cur / STEP_PT_BYTES), cur, STEP_PT_BYTES, [100] * N_CHUNKS

    tar_path = raw / "RoboTwin-cotrain-aloha_agilex-joint-0.tar.gz"
    if tar_path.is_file() and tar_path.stat().st_size == CKPT_BYTES:
        return "VERIFY_TAR", 0.99, CKPT_BYTES, CKPT_BYTES, [100] * N_CHUNKS

    asm = raw / "RoboTwin-cotrain-aloha_agilex-joint-0.tar.gz.assembling"
    if asm.is_file():
        cur = asm.stat().st_size
        return "ASSEMBLING", min(0.99, cur / CKPT_BYTES), cur, CKPT_BYTES, [100] * N_CHUNKS

    parts_dir = raw / "ckpt_parts"
    if parts_dir.is_dir():
        per_chunk = []
        total = 0
        for i in range(N_CHUNKS):
            expected = min(CHUNK_SIZE, CKPT_BYTES - i * CHUNK_SIZE)
            b = 0
            p = parts_dir / f"part_{i:02d}"
            f = parts_dir / f"part_{i:02d}.frag"
            if p.is_file():
                b += p.stat().st_size
            if f.is_file():
                b += f.stat().st_size
            b = min(b, expected)
            total += b
            per_chunk.append(int(b * 100 // expected))
        return "DOWNLOADING_8X", total / CKPT_BYTES, total, CKPT_BYTES, per_chunk

    legacy = raw / "RoboTwin-cotrain-aloha_agilex-joint-0.tar.gz.part"
    if legacy.is_file():
        cur = legacy.stat().st_size
        return "DOWNLOADING_1X", cur / CKPT_BYTES, cur, CKPT_BYTES, []

    return "WAITING", 0.0, 0, CKPT_BYTES, []


def qwen_state(work: Path) -> tuple[str, float, str]:
    log = work / "build_qwen.log"
    last = ""
    text = ""
    if log.is_file():
        text = log.read_text(errors="replace")
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        if lines:
            last = lines[-1][-76:]
    if "QWEN_ENV_OK" in text or "Qwen env already ready" in text:
        return "DONE", 1.0, last or "QWEN_ENV_OK"
    if "Installing collected packages" in text:
        return "INSTALLING", 0.85, last
    if "[2/2] Installing Qwen3-VL" in text:
        return "PIP_DL", 0.55, last
    if "[1/2] Creating" in text:
        return "CONDA_INIT", 0.20, last
    return "NOT_STARTED", 0.0, last


def main() -> int:
    once = "--once" in sys.argv
    interval = 2.0
    root = detect_share_root()
    work = Path(os.environ.get("WORK_DIR", str(root / "users/sj/vlm_wam_50task"))).resolve()

    history: deque[tuple[float, int]] = deque(maxlen=15)  # ~30s rolling window
    prev_phase = ""
    clean_ok = count_clean_ok(work / "assets/clean")
    last_clean_t = time.time()

    if once:
        p0, _, b0, _, _ = ckpt_state(work)
        prev_phase = p0
        history.append((time.time(), b0))
        time.sleep(2.0)

    try:
        while True:
            now = time.time()
            if clean_ok < 50 and (now - last_clean_t > 10):
                clean_ok = count_clean_ok(work / "assets/clean")
                last_clean_t = now

            phase, frac, cur_b, tot_b, chunks = ckpt_state(work)
            if phase != prev_phase:
                history.clear()
                prev_phase = phase
            speed_str = "--"
            eta_str = "--"
            if phase in ("DOWNLOADING_8X", "DOWNLOADING_1X", "ASSEMBLING", "EXTRACTING"):
                history.append((now, cur_b))
                if len(history) >= 2:
                    dt = history[-1][0] - history[0][0]
                    db = history[-1][1] - history[0][1]
                    if dt > 0.5 and db >= 0:
                        spd = db / dt
                        speed_str = f"{spd / 1e6:.2f} MB/s"
                        eta_str = fmt_eta((tot_b - cur_b) / spd if spd > 1e4 else None)
            elif phase == "DONE":
                speed_str = "完成"
                eta_str = "00m 00s"

            q_phase, q_frac, q_last = qwen_state(work)
            ckpt_alive = pid_alive(work / "fast_ckpt.pid") or pid_alive(work / "download.pid")

            if not once:
                sys.stdout.write("\033[2J\033[H")
            print(f"================ VLM-WAM CPU 准备实时看板 ({time.strftime('%H:%M:%S')}) ================")
            c_tag = "DONE" if clean_ok == 50 else "RUNNING"
            print(f"[1] Clean 50 任务  {bar(clean_ok / 50)} {clean_ok:2d}/50 ({clean_ok * 2:5.1f}%) | {c_tag}")
            print(
                f"[2] 榜单权重 9.65G {bar(frac)} {cur_b / 1e9:4.2f}/{tot_b / 1e9:.2f} GB ({frac * 100:5.1f}%)"
                f" | {speed_str} | ETA {eta_str} | {phase} (alive={ckpt_alive})"
            )
            if chunks and phase == "DOWNLOADING_8X":
                c_line = " ".join(f"c{i}:{pct:3d}%" for i, pct in enumerate(chunks))
                print(f"    8 分片进度: {c_line}")
            print(f"[3] Qwen 独立环境  {bar(q_frac)} {q_phase}")
            if q_last:
                print(f"    最新日志: {q_last}")
            print("----------------------------------------------------------------------------")
            if clean_ok == 50 and phase == "DONE" and q_phase == "DONE":
                print("ALL_READY! 全部 CPU 准备已完成，可以运行 check_cpu_ready.sh 和 index --require-all 了。")
                break
            if once:
                break
            print("每 2 秒自动刷新 | 按 Ctrl+C 仅退出看板（不影响后台下载与安装）")
            sys.stdout.flush()
            time.sleep(interval)
    except KeyboardInterrupt:
        print("\n已退出看板，后台进程继续运行。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
