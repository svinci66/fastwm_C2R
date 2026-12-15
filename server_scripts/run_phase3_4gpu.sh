#!/usr/bin/env bash
# Independent single-block interventions. The Phase 2 source is read-only.
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export WORK_DIR="${WORK_DIR:-$(dirname "$repo")}"
source "$WORK_DIR/activate.sh"
cd "$repo/vlm_wam_50task_kit"
name="${RUN_NAME:-phase3_single}"
source_name="${PHASE2_NAME:-phase2_core}"
[[ "$name" =~ ^[a-zA-Z0-9_-]+$ && "$source_name" =~ ^[a-zA-Z0-9_-]+$ && "$name" != "$source_name" ]] || { echo "Invalid or overlapping run names"; exit 2; }
source_dir="$WORK_DIR/runs/diagnostics/$source_name"
[[ -f "$source_dir/plan.json" ]] || { echo "Missing Phase 2 plan in $source_dir"; exit 2; }
out="$WORK_DIR/runs/diagnostics/$name"
mkdir -p "$out/logs"
exec 9>"$out/.launch.lock"
worker=("$VLM_WAM_FASTWAM_PYTHON" -B -u "$repo/server_scripts/phase3_worker.py")

export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLM_WAM_QWEN_BATCH=1
if [[ -n "${ROBOTWIN_OIDN_DIR:-}" ]]; then
  export LD_LIBRARY_PATH="$ROBOTWIN_OIDN_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  export LD_PRELOAD="$ROBOTWIN_OIDN_DIR/libOpenImageDenoise_core.so.2.5.1:$ROBOTWIN_OIDN_DIR/libOpenImageDenoise.so.2.5.1${LD_PRELOAD:+:$LD_PRELOAD}"
fi
cmd=("$VLM_WAM_FASTWAM_PYTHON" -B -u -m evaluation.phase3)
args=(--out "$out" --source "$source_dir")
stamp="$(date +%Y%m%d_%H%M%S)_$$"
if [[ "${1:-}" == --recover ]]; then
  [[ $# -eq 1 && "${SHARD:-}" =~ ^[0-3]$ && "${GPUS:-}" =~ ^[0-9]+$ ]] || {
    echo "Set SHARD and one allocated GPU ID in GPUS for --recover"; exit 2;
  }
  [[ -f "$out/plan.json" ]] || { echo "Missing existing plan: $out"; exit 1; }
  exec 8>"$out/.shard_$SHARD.lock"
  flock -n 8 || { echo "Shard $SHARD already active"; exit 1; }
  if ! flock -n 9; then
    # The old launcher has no per-shard locks. Only allow a verified failed pre-rollout reset.
    logs=("$out"/logs/shard_"${SHARD}"_*.log)
    last="${logs[-1]}"
    if [[ ! -f "$last" ]] || ! tail -n 5 "$last" | grep -q 'envs.utils.create_actor.UnStableError:' ||
        ! grep -q '^\[WARMUP\]' "$last" || grep -q '^\[START\]' "$last"; then
      echo "No terminal warmup failure for shard $SHARD. Refusing concurrent recovery."; exit 1
    fi
  fi
  file="$out/logs/recover_${SHARD}_$stamp.log"
  echo "Recovering only shard=$SHARD gpu=$GPUS log=$file"
  CUDA_VISIBLE_DEVICES="$GPUS" "${worker[@]}" "${args[@]}" --shard "$SHARD" --recover 2>&1 | tee "$file"
  echo "Recovered shard $SHARD. Waiting for original launcher before final summary."
  flock 9
  exec "${cmd[@]}" summary "${args[@]}"
fi
flock -n 9 || { echo "Already running: $out"; exit 1; }
if [[ "${1:-}" == --summary ]]; then
  exec "${cmd[@]}" summary "${args[@]}"
fi
[[ $# -eq 0 ]] || { echo "Usage: $0 [--summary|--recover]"; exit 2; }
IFS=, read -r -a devices <<< "${GPUS:-${CUDA_VISIBLE_DEVICES-0,1,2,3}}"
[[ ${#devices[@]} -eq 4 ]] || { echo "Set GPUS to four allocated CUDA device IDs."; exit 2; }
[[ "$(printf '%s\n' "${devices[@]}" | sort -u | wc -l)" -eq 4 ]] || { echo "Duplicate GPUs"; exit 2; }
export CUDA_VISIBLE_DEVICES="$(IFS=,; echo "${devices[*]}")"
echo "Output: $out | GPUs: $CUDA_VISIBLE_DEVICES | reference: $source_dir"
"${cmd[@]}" prepare "${args[@]}"
pids=()
trap 'kill "${pids[@]}" 2>/dev/null || true; exit 130' INT TERM
for i in 0 1 2 3; do
  file="$out/logs/shard_${i}_$stamp.log"
  echo "[START] shard=$i gpu=${devices[$i]} log=$file"
  CUDA_VISIBLE_DEVICES="${devices[$i]}" flock -n -F "$out/.shard_$i.lock" "${worker[@]}" "${args[@]}" --shard "$i" >"$file" 2>&1 &
  pids+=("$!")
done
rc=0
for i in 0 1 2 3; do
  if ! wait "${pids[$i]}"; then
    echo "[ERROR] shard $i"
    tail -n 30 "$out/logs/shard_${i}_$stamp.log" || true
    rc=1
  fi
done
trap - INT TERM
"${cmd[@]}" summary "${args[@]}" || rc=1
if (( rc )); then
  echo "Incomplete or worker error. Inspect logs, then run again with the same RUN_NAME and PHASE2_NAME."
fi
exit "$rc"
