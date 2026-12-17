#!/usr/bin/env bash
# One allocation: joint training, a paired preview, then the remaining fixed Random seeds.
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export WORK_DIR="${WORK_DIR:-$(dirname "$repo")}"
source "$WORK_DIR/activate.sh"
cd "$repo/vlm_wam_50task_kit"
run="${RUN_NAME:-mt_m1_50t_v6b}"
gpus="${GPUS:-0,1,2,3}"
preview="${PREVIEW_EPISODES:-8}"
scale="${VLM_WAM_STEP_LIMIT_SCALE:-1.0}"
export PROCS_PER_GPU="${PROCS_PER_GPU:-3}"
[[ "$run" =~ ^mt_m1_50t_v6b(_[a-zA-Z0-9_-]+)?$ ]] || { echo "Invalid V6-B RUN_NAME" >&2; exit 2; }
[[ "$gpus" =~ ^[0-9]+(,[0-9]+){3}$ && "$(tr ',' '\n' <<< "$gpus" | sort -nu | wc -l)" -eq 4 ]] || { echo "Expected four distinct GPUs" >&2; exit 2; }
[[ "$preview" =~ ^([0-9]|1[0-9])$ && "$PROCS_PER_GPU" =~ ^[1-4]$ ]] || { echo "Expected PREVIEW_EPISODES=0..19, PROCS_PER_GPU=1..4" >&2; exit 2; }
[[ "$scale" == 1.0 || "$scale" == 0.65 ]] || { echo "Use scale 1.0 or 0.65" >&2; exit 2; }
export CUDA_VISIBLE_DEVICES="$gpus" VLM_WAM_STEP_LIMIT_SCALE="$scale" NPROC_PER_NODE=4 NNODES=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export VLM_WAM_OUTPUT_DIR="$WORK_DIR/runs" VLM_WAM_PREPARED_DIR="$WORK_DIR/runs/prepared"
export VLM_WAM_MEM_CLEAN_CACHE=1 VLM_WAM_QWEN_BATCH="${VLM_WAM_QWEN_BATCH:-8}"
background="$WORK_DIR/assets/external_bg"
out="$WORK_DIR/runs/training/$run"
final="$out/checkpoints/step_010350.pt"
py="$VLM_WAM_FASTWAM_PYTHON"
mkdir -p "$out"
exec 9>"$out/.v6b.lock"
flock -n 9 || { echo "Another V6-B run is active at $out" >&2; exit 1; }
{
  echo "[V6-B] $(date -Is) run=$run GPUs=$gpus preview=$preview scale=$scale"
  "$py" -m evaluation.v6b prepare --out "$out"
  if [[ ! -s "$final" ]]; then
    test -r "$VLM_WAM_PREPARED_DIR/manifest.jsonl"
    test -d "$background"
    "$py" -c 'import torch
if torch.cuda.device_count() != 4:
    raise SystemExit("Expected four visible CUDA devices")
print("[V6-B] devices:", [torch.cuda.get_device_name(i) for i in range(4)])'
    resume=()
    if [[ -f "$out/latest.json" ]]; then
      echo "[V6-B] Resuming $(cat "$out/latest.json")"
      resume=(--resume latest)
    fi
    if (( VLM_WAM_QWEN_BATCH > 1 )); then
      if ! CUDA_VISIBLE_DEVICES="${gpus%%,*}" VLM_WAM_DUAL_SHALLOW=1 "$py" -B "$repo/server_scripts/verify_qwen_batch.py"; then
        echo "[WARN] Qwen batch parity failed. Falling back to batch=1. ETA may increase."
        export VLM_WAM_QWEN_BATCH=1
      fi
    fi
    bash launch_ddp.sh --config "$VLM_WAM_CONFIG" --run_name "$run" --v6b \
      --mode M1+ --expected_tasks 46 --exposures_per_task 14400 --global_batch 64 --workers "${DATA_WORKERS:-4}" \
      --model_width 384 --num_blocks 4 --ff_widths 1536 --refiner_channels 128 --refiner_layers 3 \
      --shallow_gate --spatial_gate --dual_shallow --shallow_dim 192 --aug_profile v3 --external_bg_dir "$background" \
      --seed 17 --gate_loss_weight 0.05 --ema_decay 0.999 --lr 0.0003 --final_lr 0.000015 --checkpoint_every 3450 "${resume[@]}"
  fi
  test -s "$final"
  "$py" -m evaluation.v6b verify --out "$out"
} 2>&1 | tee -a "$out/train.log"

export NUM_GPUS=4 VLM_WAM_EVAL_GPUS="$gpus" VLM_WAM_EVAL_CONTINUE=1
eval_root="$WORK_DIR/runs"
suffix=""
if [[ "$scale" == 0.65 ]]; then
  eval_root="$out/short65"
  suffix="_65"
fi
export VLM_WAM_FIXED_PANEL_DIR="$out/random_panel$suffix"
{
  completed=0
  for count in "$preview" 20; do
    if (( count == 0 )); then continue; fi
    for attempt in 1 2; do
      plan="$out/shards${suffix}_n${count}_p${PROCS_PER_GPU}.json"
      "$py" -m evaluation.v6b schedule --out "$out" --count "$((count-completed))" --slots "$((4*PROCS_PER_GPU))" --plan "$plan"
      echo "[V6-B] $(date -Is) Random 50 x $count scale=$scale procs_per_gpu=$PROCS_PER_GPU attempt=$attempt"
      if EVAL_TAG="${run}_random${suffix}_n${count}_${attempt}" VLM_WAM_OUTPUT_DIR="$eval_root" \
          bash "$repo/server_scripts/run_8gpu_eval.sh" --mode MT-M1+ --head-checkpoint "$final" \
          --tasks all --domains random --episodes "$count" --start-seed 100000 --shard-plan "$plan"; then
        break
      fi
      if (( attempt == 2 )); then
        echo "[V6-B] Incomplete evaluation. Rerun the same command to resume." >&2
        exit 1
      fi
      if (( PROCS_PER_GPU == 4 )); then export PROCS_PER_GPU=3; fi
      echo "[V6-B] Retrying incomplete tasks at $PROCS_PER_GPU workers/GPU, same seeds."
    done
    "$py" -m evaluation.v6b compare --out "$out" --count "$count"
    completed=$count
  done
  echo "[V6-B] $(date -Is) Complete: $out/v3_vs_v6b$suffix.json"
} 2>&1 | tee -a "$out/eval$suffix.log"
