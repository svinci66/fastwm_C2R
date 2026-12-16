#!/usr/bin/env bash
# V5 candidate C: calibrate on Clean and time disposable training updates.
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export WORK_DIR="${WORK_DIR:-$(dirname "$repo")}"
source "$WORK_DIR/activate.sh"
cd "$repo/vlm_wam_50task_kit"
run="${RUN_NAME:-v5_phase1}"
gpus="${GPUS:-0,1,2,3}"
[[ "$run" =~ ^v5_[a-zA-Z0-9_-]+$ ]] || { echo "RUN_NAME must start with v5_"; exit 2; }
[[ "$gpus" =~ ^[0-9]+(,[0-9]+){3}$ ]] || { echo "GPUS must list four devices"; exit 2; }
[[ "$(tr ',' '\n' <<< "$gpus" | sort -nu | wc -l)" -eq 4 ]] || { echo "Duplicate GPU IDs"; exit 2; }
export CUDA_VISIBLE_DEVICES="$gpus" VLM_WAM_STEP_LIMIT_SCALE=1.0
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export VLM_WAM_OUTPUT_DIR="$WORK_DIR/runs" VLM_WAM_PREPARED_DIR="$WORK_DIR/runs/prepared"
parent="$WORK_DIR/runs/training/mt_m1_50t_v3/checkpoints/step_010350.pt"
background="$WORK_DIR/assets/external_bg"
for path in "$parent" "$VLM_WAM_PREPARED_DIR/manifest.jsonl" "$background"; do
  [[ -r "$path" ]] || { echo "Missing V3 input: $path"; exit 1; }
done
base="$WORK_DIR/runs/diagnostics/$run"
mkdir -p "$base"
exec 9>"$base/.probe.lock"
flock -n 9 || { echo "Another probe is active at $base"; exit 1; }
out="$(mktemp -d "$base/attempt_$(date +%Y%m%d_%H%M%S)_XXXXXX")"
{
  echo "[V5] $(date -Is) GPUs=$gpus output=$out"
  "$VLM_WAM_FASTWAM_PYTHON" -c 'import torch
if torch.cuda.device_count() != 4:
    raise SystemExit("Expected four visible CUDA devices")
print("[V5] devices:", [torch.cuda.get_device_name(i) for i in range(4)])'
  "$VLM_WAM_FASTWAM_PYTHON" -B -m torch.distributed.run --standalone --nproc_per_node=4 probe_v5.py \
    --config "$VLM_WAM_CONFIG" --parent "$parent" --background "$background" --out "$out" \
    --workers "${DATA_WORKERS:-4}" --hours "${NIGHT_HOURS:-13}"
  test -s "$out/summary.json" && test -s "$out/report.json"
} 2>&1 | tee -a "$out/probe.log" "$base/probe.log"
