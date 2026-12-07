#!/usr/bin/env python3
"""Prepare isolated WORK_DIR/site.yaml, read-only shared asset bindings, and diagnostics.

All writes stay strictly inside WORK_DIR ($SHARE_ROOT/users/sj/vlm_wam_50task).
Never modifies any shared or other users' directories.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

QWEN_SHARD1_BYTES = 4967229296
QWEN_SHARD2_BYTES = 3908490048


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


def find_qwen_dir(root: Path) -> Path | None:
    users_dir = root / "users"
    if not users_dir.is_dir():
        return None
    for user_dir in sorted(users_dir.iterdir()):
        if not user_dir.is_dir():
            continue
        for sub in ("models/Qwen3-VL-4B-Instruct", "ckpt/Qwen3-VL-4B-Instruct", "checkpoints/Qwen3-VL-4B-Instruct"):
            cand = user_dir / sub
            s1 = cand / "model-00001-of-00002.safetensors"
            s2 = cand / "model-00002-of-00002.safetensors"
            if (
                (cand / "config.json").is_file()
                and s1.is_file()
                and s2.is_file()
                and s1.stat().st_size == QWEN_SHARD1_BYTES
                and s2.stat().st_size == QWEN_SHARD2_BYTES
            ):
                return cand
    return None


def find_bg_texture_dir(root: Path) -> Path | None:
    candidates = [
        root / "datasets/open_data/robotwin_assets/background_texture",
        root / "datasets/open_data/robotwin/robotwin_assets/background_texture",
    ]
    for child in sorted(root.iterdir()):
        if child.is_dir():
            candidates.append(child / "robotwin_assets/background_texture")
    for cand in candidates:
        if (cand / "unseen").is_dir():
            return cand
    return None


def probe_qwen_python(py: Path) -> bool:
    if not py.is_file() or not os.access(py, os.X_OK):
        return False
    env = dict(os.environ, PYTHONNOUSERSITE="1")
    code = "import torch, transformers, accelerate, safetensors; from transformers import Qwen3VLForConditionalGeneration; print('OK')"
    res = subprocess.run([str(py), "-c", code], capture_output=True, text=True, timeout=20, env=env)
    return res.returncode == 0 and "OK" in res.stdout


def find_qwen_python(root: Path, work: Path) -> Path | None:
    candidates = [work / "envs/qwen/bin/python"]
    sj_envs = root / "users/sj/conda_env/miniconda3/envs"
    if sj_envs.is_dir():
        for d in sorted(sj_envs.iterdir()):
            candidates.append(d / "bin/python")
    for py in candidates:
        try:
            if probe_qwen_python(py):
                return py
        except Exception:
            pass
    return None


def prepare_isolated_robotwin(src_rt: Path, dst_rt: Path, bg_tex: Path | None, fastwam_py: Path) -> None:
    marker = dst_rt / ".isolated_ready"
    if not marker.is_file():
        print(f"[setup] creating isolated RoboTwin tree in {dst_rt} (symlinking large assets read-only) ...")
        dst_rt.mkdir(parents=True, exist_ok=True)
        for item in sorted(src_rt.iterdir()):
            target = dst_rt / item.name
            if item.name == "assets":
                target.mkdir(parents=True, exist_ok=True)
                for aitem in sorted(item.iterdir()):
                    atarget = target / aitem.name
                    if aitem.name in ("objects", "background_texture"):
                        if not atarget.exists() and not atarget.is_symlink():
                            atarget.symlink_to(aitem)
                    else:
                        if not atarget.exists():
                            if aitem.is_dir():
                                shutil.copytree(aitem, atarget, symlinks=True)
                            else:
                                shutil.copy2(aitem, atarget)
            else:
                if not target.exists():
                    if item.is_dir():
                        shutil.copytree(item, target, symlinks=True)
                    else:
                        shutil.copy2(item, target)
        marker.write_text("ok\n")

    if bg_tex is not None:
        bt_link = dst_rt / "assets/background_texture"
        if not bt_link.exists() and not bt_link.is_symlink():
            bt_link.symlink_to(bg_tex)
            print(f"[setup] linked background_texture -> {bg_tex}")

    upd = dst_rt / "script/update_embodiment_config_path.py"
    if upd.is_file():
        res = subprocess.run(
            [str(fastwam_py), str(upd)],
            cwd=str(dst_rt),
            capture_output=True,
            text=True,
            env=dict(os.environ, PYTHONNOUSERSITE="1"),
        )
        print(f"[setup] update_embodiment_config_path exit={res.returncode}")
        if res.returncode != 0:
            print("  stderr:", res.stderr.strip()[:240])


def sync_initial_prepared(kit_dir: Path, prepared_dir: Path) -> None:
    src = kit_dir / "data_prepared"
    if not src.is_dir():
        return
    if (prepared_dir / "manifest.jsonl").is_file() and (prepared_dir / "episodes/adjust_bottle").is_dir():
        print(f"[setup] prepared_dir already initialized: {prepared_dir}")
        return
    print(f"[setup] copying 4 locked tasks from data_prepared -> {prepared_dir} ...")
    shutil.copytree(src, prepared_dir, dirs_exist_ok=True)


def main() -> int:
    root = detect_share_root()
    repo_dir = Path(__file__).resolve().parents[1]
    kit_dir = repo_dir / "vlm_wam_50task_kit"
    work = Path(os.environ.get("WORK_DIR", str(root / "users/sj/vlm_wam_50task"))).resolve()
    sj_fw = root / "users/sj/fastwam"
    fastwam_py = sj_fw / "envs/fastwam/bin/python"

    print("=== 1. Download Progress ===")
    clean_dir = work / "assets/clean"
    ok_tasks = 0
    if clean_dir.is_dir():
        ok_tasks = sum(
            1
            for t in clean_dir.iterdir()
            if (t / "aloha-agilex_clean_50/scene_info.json").is_file()
            and len(list((t / "aloha-agilex_clean_50/data").glob("episode*.hdf5"))) == 50
        )
    ckpt_pt = work / "assets/robotwin_leaderboard_fastwam/step_136320.pt"
    pid_file = work / "download.pid"
    alive = False
    if pid_file.is_file():
        pid = pid_file.read_text().strip()
        alive = subprocess.run(["kill", "-0", pid], stderr=subprocess.DEVNULL).returncode == 0
    print(f"download alive={alive} | clean={ok_tasks}/50 | step_136320.pt={ckpt_pt.is_file()}")
    log_file = work / "download.log"
    if log_file.is_file():
        for ln in log_file.read_text(errors="replace").splitlines()[-6:]:
            print(" ", ln)

    print("\n=== 2. FastWAM Env cv2 & sj Conda Diagnostics ===")
    res = subprocess.run(
        [str(fastwam_py), "-c", "import cv2; print(cv2.__version__)"],
        capture_output=True,
        text=True,
        env=dict(os.environ, PYTHONNOUSERSITE="1"),
    )
    print("fastwam cv2:", "OK " + res.stdout.strip() if res.returncode == 0 else res.stderr.strip().splitlines()[-1])
    sys_deps = sj_fw / "system_deps"
    if sys_deps.is_dir():
        print("system_deps:", [p.name for p in sorted(sys_deps.iterdir())][:12])
    sj_envs = root / "users/sj/conda_env/miniconda3/envs"
    if sj_envs.is_dir():
        print("users/sj miniconda3 envs:", [p.name for p in sorted(sj_envs.iterdir())])

    print("\n=== 3. Isolated RoboTwin & site.yaml Setup ===")
    qwen_dir = find_qwen_dir(root)
    bg_tex = find_bg_texture_dir(root)
    qwen_py = find_qwen_python(root, work)
    fastwam_src = sj_fw / "FastWAM-git"
    backbone_root = sj_fw / "checkpoints"
    iso_rt = work / "assets/RoboTwin"
    prepared_dir = work / "runs/prepared"

    print(f"qwen_dir      = {qwen_dir}")
    print(f"bg_tex        = {bg_tex}")
    print(f"qwen_python   = {qwen_py or '(NOT BUILT YET -> run build_qwen_env.sh)'}")
    print(f"fastwam_root  = {fastwam_src}")
    print(f"backbone_root = {backbone_root}")

    if (sj_fw / "RoboTwin-upstream").is_dir():
        prepare_isolated_robotwin(sj_fw / "RoboTwin-upstream", iso_rt, bg_tex, fastwam_py)
    sync_initial_prepared(kit_dir, prepared_dir)

    qwen_py_str = str(qwen_py) if qwen_py else str(work / "envs/qwen/bin/python")
    site_yaml = work / "site.yaml"
    site_content = f"""# Auto-generated site config. All writable outputs stay under {work}.
paths:
  clean_data_root: {clean_dir}
  robotwin_root: {iso_rt}
  fastwam_root: {fastwam_src}
  qwen_dir: {qwen_dir or (work / 'assets/Qwen3-VL-4B-Instruct')}
  fastwam_checkpoint: {work / 'assets/robotwin_leaderboard_fastwam/step_136320.pt'}
  dataset_stats: {work / 'assets/robotwin_leaderboard_fastwam/dataset_stats.json'}
  backbone_root: {backbone_root}
  prepared_dir: {prepared_dir}
  output_dir: {work / 'runs'}
runtime:
  fastwam_python: {fastwam_py}
  qwen_python: {qwen_py_str}
"""
    site_yaml.write_text(site_content)
    print(f"[setup] wrote {site_yaml}")

    act_sh = work / "activate.sh"
    for d in ("cache/torch_extensions", "cache/cuda", "cache/warp", "cache/pip", "tmp"):
        (work / d).mkdir(parents=True, exist_ok=True)
    act_sh.write_text(
        f"""#!/usr/bin/env bash
export SHARE_ROOT="{root}"
export WORK_DIR="{work}"
export VLM_WAM_CONFIG="{site_yaml}"
export CONFIG_PYTHON="{fastwam_py}"
export VLM_WAM_FASTWAM_PYTHON="{fastwam_py}"
export VLM_WAM_QWEN_PYTHON="{qwen_py_str}"
export PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export TORCH_EXTENSIONS_DIR="{work / 'cache/torch_extensions'}"
export CUDA_CACHE_PATH="{work / 'cache/cuda'}"
export WARP_CACHE_PATH="{work / 'cache/warp'}"
export PIP_CACHE_DIR="{work / 'cache/pip'}"
export TMPDIR="{work / 'tmp'}"
export PATH="{fastwam_py.parent}:$PATH"
"""
    )
    act_sh.chmod(0o755)
    print(f"[setup] wrote {act_sh}")

    print("\n=== 4. Asset Verification (train scope & source diff) ===")
    env = dict(os.environ, PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1")
    r_train = subprocess.run(
        [str(fastwam_py), "-m", "tools.check_assets", "--config", str(site_yaml), "--scope", "train"],
        cwd=str(kit_dir),
        capture_output=True,
        text=True,
        env=env,
    )
    print("[check --scope train]", "OK: " + r_train.stdout.strip() if r_train.returncode == 0 else r_train.stderr.strip())

    # Also compare fastwam_source & simulator files against reference snapshot (non-fatal)
    records = json.loads((kit_dir / "env/external_sha256.json").read_text())
    for grp, base in (("fastwam_source", fastwam_src), ("simulator", iso_rt)):
        missing, diff = [], []
        for row in records[grp]["files"]:
            p = base / row["name"]
            if not p.is_file():
                missing.append(row["name"])
            elif p.stat().st_size != row["bytes"]:
                diff.append(row["name"])
        print(f"[source check {grp}] total={len(records[grp]['files'])} missing={len(missing)} size_diff={len(diff)}")
        if missing:
            print("  missing sample:", missing[:6])
        if diff:
            print("  size_diff sample:", diff[:6])

    return 0


if __name__ == "__main__":
    sys.exit(main())
