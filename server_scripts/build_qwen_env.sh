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
SRC_SP="$SHARE_ROOT/users/sj/fastwam/envs/fastwam/lib/python3.10/site-packages"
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

# Stop any hung older pip install into ENV_DIR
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
    "$SHARE_ROOT/users/sj/fastwam/envs/fastwam/bin/python" -m venv --copies "$ENV_DIR"
  fi
fi

if [[ -d "$SRC_SP/torch" && ! -d "$DST_SP/torch" ]]; then
  echo "[2/3] Seeding torch/torchvision/triton/nvidia (read-only copy from users/sj/fastwam, same py3.10) ..."
  "$ENV_DIR/bin/python" - "$SRC_SP" "$DST_SP" <<'PY'
from pathlib import Path
import shutil, sys

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
prefixes = ("torch", "torchgen", "functorch", "torchvision", "triton", "nvidia")
copied = 0
for item in sorted(src.iterdir()):
    name = item.name
    if any(name == p or name.startswith(p + "-") or name.startswith(p + "_") or name.startswith(p + ".") for p in prefixes):
        target = dst / name
        if target.exists():
            continue
        if item.is_dir():
            shutil.copytree(item, target, symlinks=True)
        else:
            shutil.copy2(item, target)
        copied += 1
        print(f"  copied {name}", flush=True)
print(f"Seeded {copied} torch/CUDA entries into {dst}", flush=True)
PY
fi

echo "[3/3] Installing lightweight Qwen3-VL packages into $ENV_DIR ..."
"$ENV_DIR/bin/pip" install --cache-dir "$PIP_CACHE_DIR" --progress-bar off --default-timeout 60 \
  --extra-index-url https://download.pytorch.org/whl/cu128 \
  torch==2.7.1+cu128 \
  torchvision==0.22.1+cu128 \
  triton==3.3.1 \
  transformers==4.57.3 \
  accelerate==1.14.0 \
  tokenizers==0.22.2 \
  huggingface-hub==0.36.2 \
  safetensors==0.8.0 \
  numpy==2.2.6 \
  Pillow==12.3.0 \
  PyYAML==6.0.3

check_env
python3 "$SCRIPT_DIR/setup_site.py"
