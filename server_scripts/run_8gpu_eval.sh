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
echo "=== Launching $NUM_GPUS-shard evaluation (logs: $LOG_DIR) ==="
echo "Args: ${ARGS[*]}"

pids=()
for ((g = 0; g < NUM_GPUS; g++)); do
  CUDA_VISIBLE_DEVICES="$g" ./server.sh evaluate --config "$VLM_WAM_CONFIG" \
    "${ARGS[@]}" --num-shards "$NUM_GPUS" --shard-index "$g" \
    > "$LOG_DIR/shard_${g}.log" 2>&1 &
  pids+=("$!")
done

failed=0
for i in "${!pids[@]}"; do
  if ! wait "${pids[$i]}"; then
    echo "[ERROR] Shard $i failed! Check $LOG_DIR/shard_${i}.log" >&2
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
