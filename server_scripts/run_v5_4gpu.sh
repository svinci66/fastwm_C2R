#!/usr/bin/env bash
# Single allocation. The diagnostic-only launcher still never starts formal training.
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export WORK_DIR="${WORK_DIR:-$(dirname "$repo")}"
source "$WORK_DIR/activate.sh"
cd "$repo/vlm_wam_50task_kit"
run="${RUN_NAME:-mt_m1_50t_v5}"
gpus="${GPUS:-0,1,2,3}"
[[ "$run" =~ ^mt_m1_50t_v5(_[a-zA-Z0-9_-]+)?$ ]] || { echo "Invalid V5 RUN_NAME" >&2; exit 2; }
[[ "$gpus" =~ ^[0-9]+(,[0-9]+){3}$ ]] || { echo "GPUS must list four devices" >&2; exit 2; }
[[ "$(tr ',' '\n' <<< "$gpus" | sort -nu | wc -l)" -eq 4 ]] || { echo "Duplicate GPUs" >&2; exit 2; }
export CUDA_VISIBLE_DEVICES="$gpus" VLM_WAM_STEP_LIMIT_SCALE=1.0
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export VLM_WAM_OUTPUT_DIR="$WORK_DIR/runs" VLM_WAM_PREPARED_DIR="$WORK_DIR/runs/prepared"
parent="$WORK_DIR/runs/training/mt_m1_50t_v3/checkpoints/step_010350.pt"
background="$WORK_DIR/assets/external_bg"
out="$WORK_DIR/runs/training/$run"
mkdir -p "$out"
exec 9>"$out/.v5.lock"
flock -n 9 || { echo "Another V5 run is active at $out" >&2; exit 1; }
py="$VLM_WAM_FASTWAM_PYTHON"
{
  echo "[V5] $(date -Is) run=$run GPUs=$gpus full limits, single allocation"
  "$py" -m evaluation.v5 prepare --out "$out"
  if [[ ! -s "$out/completed.json" ]]; then
    for path in "$parent" "$VLM_WAM_PREPARED_DIR/manifest.jsonl" "$background"; do
      [[ -r "$path" ]] || { echo "Missing V3 input: $path" >&2; exit 1; }
    done
    "$py" -c 'import torch
if torch.cuda.device_count() != 4:
    raise SystemExit("Expected four visible CUDA devices")
print("[V5] devices:", [torch.cuda.get_device_name(i) for i in range(4)])'
    "$py" -B -m torch.distributed.run --standalone --nproc_per_node=4 train_v5.py \
      --config "$VLM_WAM_CONFIG" --parent "$parent" --background "$background" --out "$out" \
      --workers "${DATA_WORKERS:-4}" --hours "${NIGHT_HOURS:-13}"
  fi
  test -s "$out/completed.json"
} 2>&1 | tee -a "$out/train.log"
final="$("$py" -m evaluation.v5 verify --out "$out")"
[[ -s "$final" ]] || { echo "Missing verified V5 EMA" >&2; exit 1; }
export VLM_WAM_FIXED_PANEL_DIR="$out/random_panel"
export NUM_GPUS=4 PROCS_PER_GPU=3 VLM_WAM_EVAL_GPUS="$gpus" VLM_WAM_EVAL_CONTINUE=1
{
  echo "[V5] $(date -Is) evaluating $final, Random 50 x 20, step limits 1.0"
  for attempt in 1 2; do
    if EVAL_TAG="${run}_random_full_${attempt}" bash "$repo/server_scripts/run_8gpu_eval.sh" \
        --mode MT-M1+ --head-checkpoint "$final" --tasks all --domains random --episodes 20 --start-seed 100000; then
      break
    fi
    if (( attempt == 2 )); then
      echo "[V5] Evaluation incomplete. Rerun the same command to resume." >&2
      exit 1
    fi
    echo "[V5] Retrying incomplete evaluation shards on the same panel."
  done
  "$py" -m evaluation.v5 compare --out "$out"
  test -s "$out/v3_vs_v5.json"
} 2>&1 | tee -a "$out/eval.log"
