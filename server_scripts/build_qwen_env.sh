#!/usr/bin/env bash
# Build isolated vlm-wam-qwen environment under $WORK_DIR/envs/qwen (CPU node OK).
set -euo pipefail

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
export PIP_CACHE_DIR="$SHARE_ROOT/users/sj/fastwam/cache/pip"
export CONDA_PKGS_DIRS="$WORK_DIR/cache/conda_pkgs"
export TMPDIR="$WORK_DIR/tmp"
export PYTHONNOUSERSITE=1
mkdir -p "$WORK_DIR/envs" "$CONDA_PKGS_DIRS" "$TMPDIR"

check_env() {
  local py_real
  py_real="$(python3 -c 'import os,sys; print(os.path.realpath(sys.argv[1]))' "$ENV_DIR/bin/python")"
  "$py_real" -c "import torch, transformers, accelerate, safetensors; from transformers import Qwen3VLForConditionalGeneration; print('QWEN_ENV_OK', '$py_real', torch.__version__, transformers.__version__)"
}

if [[ -x "$ENV_DIR/bin/python" ]] && check_env 2>/dev/null; then
  echo "Qwen env already ready: $ENV_DIR"
  exit 0
fi

if [[ ! -x "$ENV_DIR/bin/python" ]]; then
  echo "[1/2] Creating isolated Python 3.10.20 prefix at $ENV_DIR ..."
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

echo "[2/2] Installing Qwen3-VL requirements into $ENV_DIR ..."
"$ENV_DIR/bin/pip" install --cache-dir "$PIP_CACHE_DIR" \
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
