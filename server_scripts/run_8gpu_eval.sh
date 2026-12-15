#!/usr/bin/env bash
# 8-GPU sharded closed-loop RoboTwin evaluation + automatic summary.
# Example (fast 20-ep 50-task scan, then resume to 100-ep official benchmark):
#   bash server_scripts/run_8gpu_eval.sh --mode MT-M1+ --head-checkpoint ../runs/training/mt_m1_50t_base/checkpoints/step_004500.pt --episodes 20
#   bash server_scripts/run_8gpu_eval.sh --mode MT-M1+ --head-checkpoint ../runs/training/mt_m1_50t_base/checkpoints/step_004500.pt --episodes 100
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
KIT_DIR="$(cd "$SCRIPT_DIR/../vlm_wam_50task_kit" && pwd)"

if [[ -z "${SHARE_ROOT:-}" ]]; then
  for d in /data/share/*; do
    if [[ -d "$d/users/sj" ]]; then
      export SHARE_ROOT="$d"
      break
    fi
  done
fi
export WORK_DIR="${WORK_DIR:-$SHARE_ROOT/users/sj/vlm_wam_50task}"
# shellcheck disable=SC1090
source "$WORK_DIR/activate.sh"

NUM_GPUS="${NUM_GPUS:-$(nvidia-smi -L | wc -l)}"
PROCS_PER_GPU="${PROCS_PER_GPU:-3}"
STAGGER_SECONDS="${STAGGER_SECONDS:-15}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-2}"
export VLM_WAM_EVAL_CONTINUE="${VLM_WAM_EVAL_CONTINUE:-1}"
export VLM_WAM_STEP_LIMIT_SCALE="${VLM_WAM_STEP_LIMIT_SCALE:-0.65}"
TOTAL_SHARDS=$((NUM_GPUS * PROCS_PER_GPU))
TAG="${EVAL_TAG:-eval_$(date +%Y%m%d_%H%M%S)}"
LOG_DIR="$WORK_DIR/runs/logs/$TAG"
mkdir -p "$LOG_DIR"

# Resolve any relative --head-checkpoint against caller's CWD before cd into KIT_DIR
ARGS=()
while (($#)); do
  case "$1" in
    --head-checkpoint)
      CKPT_ABS="$(python3 -c 'import os,sys; print(os.path.abspath(sys.argv[1]))' "$2")"
      ARGS+=(--head-checkpoint "$CKPT_ABS")
      shift 2
      ;;
    --head-checkpoint=*)
      CKPT_ABS="$(python3 -c 'import os,sys; print(os.path.abspath(sys.argv[1]))' "${1#--head-checkpoint=}")"
      ARGS+=(--head-checkpoint "$CKPT_ABS")
      shift
      ;;
    *)
      ARGS+=("$1")
      shift
      ;;
  esac
done

cd "$KIT_DIR"
echo "=== Launching $TOTAL_SHARDS-shard evaluation ($NUM_GPUS GPUs x $PROCS_PER_GPU procs, stagger=${STAGGER_SECONDS}s, step_limit_scale=${VLM_WAM_STEP_LIMIT_SCALE}) ==="
echo "Logs: $LOG_DIR | Args: ${ARGS[*]}"

# A caller can select physical devices explicitly. Keep the legacy default 0..N-1.
IFS=, read -r -a selected_gpus <<< "${VLM_WAM_EVAL_GPUS:-}"
if (( ${#selected_gpus[@]} && ${#selected_gpus[@]} != NUM_GPUS )); then
  echo "VLM_WAM_EVAL_GPUS must match NUM_GPUS" >&2
  exit 2
fi
pids=()
for ((slot = 0; slot < PROCS_PER_GPU; slot++)); do
  if (( slot > 0 && STAGGER_SECONDS > 0 )); then
    echo "Waiting ${STAGGER_SECONDS}s before starting slot $slot (avoids simultaneous T5 peak) ..."
    sleep "$STAGGER_SECONDS"
  fi
  for ((g = 0; g < NUM_GPUS; g++)); do
    idx=$((slot * NUM_GPUS + g))
    CUDA_VISIBLE_DEVICES="${selected_gpus[$g]:-$g}" ./server.sh evaluate --config "$VLM_WAM_CONFIG" \
      "${ARGS[@]}" --num-shards "$TOTAL_SHARDS" --shard-index "$idx" \
      > "$LOG_DIR/shard_${idx}_gpu${g}.log" 2>&1 &
    pids+=("$!")
  done
done

failed=0
for i in "${!pids[@]}"; do
  if ! wait "${pids[$i]}"; then
    echo "[ERROR] Shard $i failed! Tail of $LOG_DIR/shard_${i}_gpu*.log:" >&2
    tail -n 25 "$LOG_DIR"/shard_${i}_gpu*.log >&2 || true
    failed=1
  else
    echo "[DONE]  Shard $i finished."
  fi
done

if [[ "$failed" -ne 0 ]]; then
  echo "Re-run the same command to resume only incomplete episodes." >&2
  exit 1
fi

echo "=== Final Summary ==="
./server.sh evaluate --config "$VLM_WAM_CONFIG" "${ARGS[@]}" --summarize
