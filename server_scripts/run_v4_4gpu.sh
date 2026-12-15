#!/usr/bin/env bash
# Train the V4 adapter, then evaluate only the final EMA on the fixed V3 Random panel.
set -euo pipefail
scripts="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
kit="$scripts/../vlm_wam_50task_kit"
export WORK_DIR="${WORK_DIR:-$(cd "$scripts/../.." && pwd)}"
source "$WORK_DIR/activate.sh"
run="${RUN_NAME:-mt_m1_50t_v4}"
gpus="${GPUS:-0,1,2,3}"
[[ "$run" =~ ^[a-zA-Z0-9_-]+$ && "$run" != mt_m1_50t_v[23] ]] || { echo "Invalid V4 RUN_NAME" >&2; exit 2; }
[[ "$gpus" =~ ^[0-9]+(,[0-9]+){3}$ ]] || { echo "GPUS must list four devices" >&2; exit 2; }
export VLM_WAM_STEP_LIMIT_SCALE=1.0
export CUDA_VISIBLE_DEVICES="$gpus" NPROC_PER_NODE=4 NNODES=1
export VLM_WAM_MEM_CLEAN_CACHE=1 VLM_WAM_QWEN_BATCH="${VLM_WAM_QWEN_BATCH:-8}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
parent="$WORK_DIR/runs/training/mt_m1_50t_v3/checkpoints/step_010350.pt"
background="$WORK_DIR/assets/external_bg"
out="$WORK_DIR/runs/training/$run"
export VLM_WAM_OUTPUT_DIR="$WORK_DIR/runs" VLM_WAM_PREPARED_DIR="$WORK_DIR/runs/prepared"
final="$out/checkpoints/step_015525.pt"
export VLM_WAM_FIXED_PANEL_DIR="$out/random_panel"
mkdir -p "$out"
cd "$kit"
train_v4() {
  echo "[V4] $(date -Is) run=$run GPUs=$gpus steps=15525 log=$out/train.log"
  if [[ -s "$final" ]]; then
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
    --mode M1+ --expected_tasks 46 --exposures_per_task 21600 --global_batch 64 --workers "${DATA_WORKERS:-4}" \
    --model_width 384 --num_blocks 4 --ff_widths 1536 --refiner_channels 128 --refiner_layers 3 \
    --shallow_gate --spatial_gate --dual_shallow --shallow_dim 192 --aug_profile v3 --external_bg_dir "$background" \
    --seed 17 --ema_decay 0.999 --lr 0.0003 --final_lr 0.000015 --checkpoint_every 5175 "${resume[@]}"
  echo "[V4] Training complete."
}

eval_v4() {
  echo "[V4] $(date -Is) Random 50 x 20, VLM_WAM_STEP_LIMIT_SCALE=$VLM_WAM_STEP_LIMIT_SCALE"
  export NUM_GPUS=4 PROCS_PER_GPU=3 VLM_WAM_EVAL_GPUS="$gpus" VLM_WAM_EVAL_CONTINUE=1
  local attempt
  for attempt in 1 2; do
    if EVAL_TAG="${run}_random_full_${attempt}" bash "$scripts/run_8gpu_eval.sh" \
        --mode MT-M1+ --head-checkpoint "$final" --tasks all --domains random --episodes 20 --start-seed 100000; then
      return 0
    fi
    if (( attempt == 1 )); then
      echo "[V4] Retrying incomplete evaluation jobs with the same seeds."
    fi
  done
  echo "[V4] Evaluation incomplete. See shard logs and rerun this command to resume." >&2
  return 1
}

# Validate the existing reference before spending the night training. Only the
# evaluation workers consume the copy of the panel, never the optimizer.
"$VLM_WAM_FASTWAM_PYTHON" -m evaluation.v4 prepare --out "$out" 2>&1 | tee -a "$out/train.log"
train_v4 2>&1 | tee -a "$out/train.log"
"$VLM_WAM_FASTWAM_PYTHON" -m evaluation.v4 verify --out "$out" 2>&1 | tee -a "$out/train.log"
eval_v4 2>&1 | tee -a "$out/eval.log"
"$VLM_WAM_FASTWAM_PYTHON" -m evaluation.v4 compare --out "$out" 2>&1 | tee -a "$out/eval.log"
