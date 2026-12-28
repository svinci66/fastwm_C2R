#!/usr/bin/env bash
# Single-node Clean evaluation. No training.
set -euo pipefail
run=clean_native_vs_v3_20261228_8gpu
mode=()
if [[ "${1:-}" == --v3-only ]]; then
    run=clean_v3_only_20261228_8gpu
    mode=(--v3-only)
    shift
fi
if (( $# > 1 )) || [[ $# == 1 && "$1" != --preflight ]]; then
    echo "Usage: bash server_scripts/run_clean_pair_8gpu.sh [--v3-only] [--preflight]" >&2
    exit 2
fi
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
export WORK_DIR="$(dirname "$repo")"
[[ "$repo" == "$WORK_DIR/repo" ]] || { echo "Use the server checkout under vlm_wam_50task/repo" >&2; exit 2; }
S="$WORK_DIR/runs/$run"
mkdir -p "$S"
exec 9>>"$S/.run.lock"
flock -n 9 || { echo "Another Clean evaluation is active" >&2; exit 75; }
cd "$repo"
exec > >(tee -a "$S/run.log") 2>&1
date -Is
echo "[clean] Run $run"
if [[ "${1:-}" == --preflight ]]; then
    export CUDA_VISIBLE_DEVICES=''
else
    python3 -B server_scripts/bootstrap_container.py
fi
source "$WORK_DIR/activate.sh"
export VLM_WAM_OUTPUT_DIR="$S" VLM_WAM_STEP_LIMIT_SCALE=1.0
unset VLM_WAM_FIXED_PANEL_DIR
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONHASHSEED=0
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
echo "[clean] CUBLAS_WORKSPACE_CONFIG=${CUBLAS_WORKSPACE_CONFIG-unset}"
exec "$VLM_WAM_FASTWAM_PYTHON" -B server_scripts/clean_pair/launch.py "${mode[@]}" "$@"
