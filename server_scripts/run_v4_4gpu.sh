#!/usr/bin/env bash
# Train only. The server already has V3, the registered Clean frames and the texture bank.
set -euo pipefail
scripts="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
kit="$scripts/../vlm_wam_50task_kit"
export WORK_DIR="${WORK_DIR:-$(cd "$scripts/../.." && pwd)}"
source "$WORK_DIR/activate.sh"
run="${RUN_NAME:-mt_m1_50t_v4}"
gpus="${GPUS:-0,1,2,3}"
[[ "$run" =~ ^[a-zA-Z0-9_-]+$ && "$run" != mt_m1_50t_v[23] ]] || { echo "Invalid V4 RUN_NAME" >&2; exit 2; }
[[ "$gpus" =~ ^[0-9]+(,[0-9]+){3}$ ]] || { echo "GPUS must list four devices" >&2; exit 2; }
export CUDA_VISIBLE_DEVICES="$gpus" NPROC_PER_NODE=4 NNODES=1
export VLM_WAM_MEM_CLEAN_CACHE=1 VLM_WAM_QWEN_BATCH="${VLM_WAM_QWEN_BATCH:-8}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
parent="$WORK_DIR/runs/training/mt_m1_50t_v3/checkpoints/step_010350.pt"
background="$WORK_DIR/assets/external_bg"
out="$WORK_DIR/runs/training/$run"
export VLM_WAM_OUTPUT_DIR="$WORK_DIR/runs" VLM_WAM_PREPARED_DIR="$WORK_DIR/runs/prepared"
mkdir -p "$out"
cd "$kit"
train_v4() {
  echo "[V4] $(date -Is) run=$run GPUs=$gpus steps=31050 log=$out/train.log"
  if [[ -s "$out/checkpoints/step_031050.pt" ]]; then
    echo "[V4] Final checkpoint already exists. Skipping training."
    return 0
  fi
  for path in "$parent" "$VLM_WAM_PREPARED_DIR/manifest.jsonl" "$background"; do
    [[ -r "$path" ]] || { echo "Missing V3 input: $path" >&2; return 1; }
  done
  "$VLM_WAM_FASTWAM_PYTHON" -c 'import torch
if torch.cuda.device_count() != 4:
    raise SystemExit("Expected four visible CUDA devices")
print("[V4] devices:", [torch.cuda.get_device_name(i) for i in range(4)])'
  local -a resume=()
  if [[ -f "$out/latest.json" ]]; then
    echo "[V4] Resuming $(cat "$out/latest.json")"
    resume=(--resume latest)
  fi
  if (( VLM_WAM_QWEN_BATCH > 1 )); then
    if ! CUDA_VISIBLE_DEVICES="${gpus%%,*}" VLM_WAM_DUAL_SHALLOW=1 "$VLM_WAM_FASTWAM_PYTHON" -B "$scripts/verify_qwen_batch.py"; then
      echo "[WARN] Qwen parity check failed. Switching to batch=1. Training may take longer."
      export VLM_WAM_QWEN_BATCH=1
    fi
  fi
  echo "[V4] Qwen batch=$VLM_WAM_QWEN_BATCH. Verifying V3 assets and launching DDP."
  bash "$kit/launch_ddp.sh" --config "$VLM_WAM_CONFIG" --run_name "$run" --v4_parent "$parent" \
    --mode M1+ --expected_tasks 46 --exposures_per_task 43200 --global_batch 64 --workers "${DATA_WORKERS:-4}" \
    --model_width 384 --num_blocks 4 --ff_widths 1536 --refiner_channels 128 --refiner_layers 3 \
    --shallow_gate --spatial_gate --dual_shallow --shallow_dim 192 --aug_profile v3 --external_bg_dir "$background" \
    --seed 17 --ema_decay 0.999 --lr 0.0003 --final_lr 0.000015 --checkpoint_every 6210 "${resume[@]}"
  echo "[V4] Training complete. No evaluation scheduled."
}
train_v4 2>&1 | tee -a "$out/train.log"
