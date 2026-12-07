#!/usr/bin/env bash
# Build isolated vlm-wam-qwen environment under $WORK_DIR/envs/qwen (CPU node OK).
# Reuses already-installed torch/torchvision/triton/nvidia CUDA packages (read-only)
# from users/sj/fastwam/envs/fastwam (same Python 3.10.20) to avoid re-downloading ~3.5 GB.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ -z "${SHARE_ROOT:-}" ]]; then
  for d in /data/share/*; do
    if [[ -d "$d/users/sj" ]]; then
      export SHARE_ROOT="$d"
      break
    fi
  done
fi
: "${SHARE_ROOT:?Set SHARE_ROOT}"

export WORK_DIR="${WORK_DIR:-$SHARE_ROOT/users/sj/vlm_wam_50task}"
ENV_DIR="$WORK_DIR/envs/qwen"
SRC_ENV="$SHARE_ROOT/users/sj/fastwam/envs/fastwam"
SRC_SP="$SRC_ENV/lib/python3.10/site-packages"
DST_SP="$ENV_DIR/lib/python3.10/site-packages"
export PIP_CACHE_DIR="$WORK_DIR/cache/pip"
export CONDA_PKGS_DIRS="$WORK_DIR/cache/conda_pkgs"
export TMPDIR="$WORK_DIR/tmp"
export PYTHONNOUSERSITE=1
mkdir -p "$WORK_DIR/envs" "$PIP_CACHE_DIR" "$CONDA_PKGS_DIRS" "$TMPDIR"

check_env() {
  local py_real
  py_real="$(python3 -c 'import os,sys; print(os.path.realpath(sys.argv[1]))' "$ENV_DIR/bin/python")"
  "$py_real" -c "import torch, torchvision, triton, transformers, accelerate, safetensors, numpy, PIL, yaml; from transformers import Qwen3VLForConditionalGeneration; print('QWEN_ENV_OK', '$py_real', torch.__version__, transformers.__version__)"
}

if [[ -x "$ENV_DIR/bin/python" ]] && check_env 2>/dev/null; then
  echo "Qwen env already ready: $ENV_DIR"
  python3 "$SCRIPT_DIR/setup_site.py" >/dev/null
  exit 0
fi

pkill -f "$ENV_DIR/bin/pip" 2>/dev/null || true
sleep 1

if [[ ! -x "$ENV_DIR/bin/python" ]]; then
  echo "[1/3] Creating isolated Python 3.10.20 prefix at $ENV_DIR ..."
  if "$SHARE_ROOT/miniconda3/bin/conda" --version >/dev/null 2>&1; then
    "$SHARE_ROOT/miniconda3/bin/conda" create -y -p "$ENV_DIR" python=3.10.20 pip -c conda-forge --override-channels
  elif "$SHARE_ROOT/users/sj/conda_env/miniconda3/bin/python" "$SHARE_ROOT/users/sj/conda_env/miniconda3/bin/conda" --version >/dev/null 2>&1; then
    "$SHARE_ROOT/users/sj/conda_env/miniconda3/bin/python" \
      "$SHARE_ROOT/users/sj/conda_env/miniconda3/bin/conda" \
      create -y -p "$ENV_DIR" python=3.10.20 pip -c conda-forge --override-channels
  else
    "$SRC_ENV/bin/python" -m venv --copies "$ENV_DIR"
  fi
fi

if [[ -d "$SRC_SP/torch" ]]; then
  echo "[2/3] Syncing torch/torchvision/triton/nvidia/cusparselt (read-only copy from users/sj/fastwam) ..."
  "$ENV_DIR/bin/python" - "$SRC_ENV" "$ENV_DIR" <<'PY'
from pathlib import Path
import shutil, sys

src_env, dst_env = Path(sys.argv[1]), Path(sys.argv[2])
src, dst = src_env / "lib/python3.10/site-packages", dst_env / "lib/python3.10/site-packages"
prefixes = ("torch", "torchgen", "functorch", "torchvision", "triton", "nvidia", "cusparselt")
for stale in list(dst.glob("nvidia_curobo*")):
    shutil.rmtree(stale, ignore_errors=True)
copied = 0
for item in sorted(src.iterdir()):
    name = item.name
    if name.startswith("nvidia_curobo"):
        continue
    if any(name == p or name.startswith(p + "-") or name.startswith(p + "_") or name.startswith(p + ".") for p in prefixes):
        target = dst / name
        if item.is_dir():
            if not target.exists() or name == "nvidia":
                shutil.copytree(item, target, symlinks=True, dirs_exist_ok=True)
                copied += 1
        elif not target.exists():
            shutil.copy2(item, target)
            copied += 1

# Also copy any libcusparseLt* or CUDA runtime .so sitting directly in conda lib/
src_lib, dst_lib = src_env / "lib", dst_env / "lib"
if src_lib.is_dir():
    for so in sorted(src_lib.glob("libcusparseLt*")):
        tgt = dst_lib / so.name
        if not tgt.exists():
            shutil.copy2(so, tgt, follow_symlinks=False)
            copied += 1
            print(f"  copied lib/{so.name}", flush=True)
print(f"Synced {copied} torch/CUDA entries into {dst_env}", flush=True)
PY
fi

if ! "$ENV_DIR/bin/python" -c "import torch" 2>/dev/null; then
  echo "[2b/3] Installing missing nvidia-cusparselt-cu12 from PyPI ..."
  "$ENV_DIR/bin/pip" install --cache-dir "$PIP_CACHE_DIR" --progress-bar off --default-timeout 30 \
    nvidia-cusparselt-cu12
fi

echo "[3/3] Ensuring lightweight Qwen3-VL packages from PyPI ..."
"$ENV_DIR/bin/pip" install --cache-dir "$PIP_CACHE_DIR" --progress-bar off --default-timeout 30 \
  transformers==4.57.3 \
  accelerate==1.14.0 \
  tokenizers==0.22.2 \
  huggingface-hub==0.36.2 \
  safetensors==0.8.0 \
  numpy==2.2.6 \
  Pillow==12.3.0 \
  PyYAML==6.0.3 \
  sympy networkx jinja2 filelock fsspec typing-extensions

check_env
python3 "$SCRIPT_DIR/setup_site.py"
