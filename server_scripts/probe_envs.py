#!/usr/bin/env python3
"""Read-only probe of server download progress, candidate Python envs, and asset paths."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys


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


PROBE_CODE = r"""
import importlib, sys
print(f"py={sys.version.split()[0]}", end="")
for mod in ["torch", "transformers", "accelerate", "safetensors", "h5py", "cv2", "yaml", "omegaconf", "einops", "sapien", "mplib", "warp", "curobo"]:
    try:
        m = importlib.import_module(mod)
        ver = getattr(m, "__version__", "ok")
        print(f" {mod}={ver}", end="")
    except Exception as e:
        print(f" {mod}=ERR({type(e).__name__})", end="")
try:
    from transformers import Qwen3VLForConditionalGeneration  # noqa: F401
    print(" qwen3vl=YES", end="")
except Exception:
    print(" qwen3vl=NO", end="")
print()
"""


def probe_python(py: Path) -> str:
    env = dict(os.environ)
    env["PYTHONNOUSERSITE"] = "1"
    try:
        res = subprocess.run(
            [str(py), "-c", PROBE_CODE],
            capture_output=True,
            text=True,
            timeout=25,
            env=env,
        )
        out = res.stdout.strip()
        if out:
            return out
        return f"EXIT {res.returncode}: {res.stderr.strip()[:160]}"
    except Exception as exc:
        return f"FAILED: {exc}"


def main() -> int:
    root = detect_share_root()
    work = Path(os.environ.get("WORK_DIR", str(root / "users/sj/vlm_wam_50task")))
    print(f"SHARE_ROOT={root}")
    print(f"WORK_DIR={work}")

    print("\n=== 1. Download Progress ===")
    pid_file = work / "download.pid"
    if pid_file.is_file():
        pid = pid_file.read_text().strip()
        alive = subprocess.run(["kill", "-0", pid], stderr=subprocess.DEVNULL).returncode == 0
        print(f"PID={pid} alive={alive}")
    clean_dir = work / "assets/clean"
    if clean_dir.is_dir():
        ok = sum(
            1
            for t in clean_dir.iterdir()
            if (t / "aloha-agilex_clean_50/scene_info.json").is_file()
            and len(list((t / "aloha-agilex_clean_50/data").glob("episode*.hdf5"))) == 50
        )
        print(f"Clean tasks verified so far: {ok}/50")
    log_file = work / "download.log"
    if log_file.is_file():
        lines = log_file.read_text(errors="replace").splitlines()
        print("--- last 15 lines of download.log ---")
        for ln in lines[-15:]:
            print(ln)

    print("\n=== 2. Candidate Python Environments ===")
    candidates = [
        root / "users/sj/fastwam/envs/fastwam/bin/python",
        root / "users/sj/fastwam/conda_envs/fastwam/bin/python",
        root / "miniconda3/envs/fastwam/bin/python",
        root / "miniconda3/envs/robotwin/bin/python",
        root / "miniconda3/envs/wam_rob/bin/python",
        root / "miniconda3/envs/qwenvl3/bin/python",
        root / "miniconda3/envs/qwen-vl/bin/python",
        root / "miniconda3/envs/qwenvla/bin/python",
        root / "evaluation_benchmark/venvs/fastwam/bin/python",
    ]
    for py in candidates:
        if py.is_file():
            rel = py.relative_to(root)
            print(f"[{rel}] {probe_python(py)}")

    print("\n=== 3. Code & Backbone Checks (users/sj/fastwam) ===")
    fw = root / "users/sj/fastwam"
    for name in ("FastWAM-git", "FastWAM-RL-server-20261026-v3", "FastWAM-main"):
        d = fw / name
        if d.is_dir():
            has_src = (d / "src").is_dir()
            has_cfg = (d / "configs").is_dir()
            has_pol = (d / "experiments/robotwin/fastwam_policy").is_dir()
            has_sim = any(d.rglob("sim_robotwin.yaml")) if has_cfg else False
            print(f"FastWAM candidate {name}: src={has_src} configs={has_cfg} policy={has_pol} sim_robotwin.yaml={has_sim}")

    rt = fw / "RoboTwin-upstream"
    if rt.is_dir():
        print(
            "RoboTwin-upstream:",
            f"envs={(rt / 'envs').is_dir()}",
            f"curobo={(rt / 'envs/curobo').is_dir()}",
            f"step_limit={(rt / 'task_config/_eval_step_limit.yml').is_file()}",
            f"update_script={(rt / 'script/update_embodiment_config_path.py').is_file()}",
            f"bg_unseen={(rt / 'assets/background_texture/unseen').is_dir()}",
        )

    bb = fw / "checkpoints"
    for rel in [
        "DiffSynth-Studio/Wan-Series-Converted-Safetensors/Wan2.2_VAE.safetensors",
        "DiffSynth-Studio/Wan-Series-Converted-Safetensors/models_t5_umt5-xxl-enc-bf16.safetensors",
        "Wan-AI/Wan2.1-T2V-1.3B/google/umt5-xxl/spiece.model",
        "Wan-AI/Wan2.1-T2V-1.3B/google/umt5-xxl/tokenizer.json",
    ]:
        p = bb / rel
        print(f"backbone {rel}: exists={p.is_file()} bytes={p.stat().st_size if p.is_file() else 0}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
