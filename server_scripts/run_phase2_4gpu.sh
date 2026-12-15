#!/usr/bin/env bash
# Independent V2/V3 replay only. No DDP, training, screening or benchmark updates.
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export WORK_DIR="${WORK_DIR:-$(dirname "$repo")}"
source "$WORK_DIR/activate.sh"
cd "$repo/vlm_wam_50task_kit"
name="${RUN_NAME:-phase2_core}"
repeats="${REPEATS:-1}"
[[ "$name" =~ ^[a-zA-Z0-9_-]+$ && "$repeats" =~ ^[12]$ ]] || { echo "Invalid RUN_NAME or REPEATS"; exit 2; }
out="$WORK_DIR/runs/diagnostics/$name"
mkdir -p "$out/logs"
exec 9>"$out/.launch.lock"
flock -n 9 || { echo "Already running: $out"; exit 1; }

export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false VLM_WAM_QWEN_BATCH=1
if [[ -n "${ROBOTWIN_OIDN_DIR:-}" ]]; then
  export LD_LIBRARY_PATH="$ROBOTWIN_OIDN_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  export LD_PRELOAD="$ROBOTWIN_OIDN_DIR/libOpenImageDenoise_core.so.2.5.1:$ROBOTWIN_OIDN_DIR/libOpenImageDenoise.so.2.5.1${LD_PRELOAD:+:$LD_PRELOAD}"
fi
cmd=("$VLM_WAM_FASTWAM_PYTHON" -B -u -m evaluation.phase2)
args=(--out "$out" --repeats "$repeats")
if [[ "${1:-}" == --summary ]]; then
  exec "${cmd[@]}" summary "${args[@]}"
fi
[[ $# -eq 0 ]] || { echo "Usage: $0 [--summary]"; exit 2; }
IFS=, read -r -a devices <<< "${GPUS:-${CUDA_VISIBLE_DEVICES-0,1,2,3}}"
[[ ${#devices[@]} -eq 4 ]] || { echo "Set GPUS to four allocated CUDA device IDs."; exit 2; }
export CUDA_VISIBLE_DEVICES="$(IFS=,; echo "${devices[*]}")"
echo "Output: $out | GPUs: $CUDA_VISIBLE_DEVICES | repeats=$repeats | expected episodes=$((48*repeats))"
"${cmd[@]}" prepare "${args[@]}"
pids=()
stamp="$(date +%Y%m%d_%H%M%S)_$$"
trap 'kill "${pids[@]}" 2>/dev/null || true; exit 130' INT TERM
for i in 0 1 2 3; do
  file="$out/logs/shard_${i}_$stamp.log"
  echo "[START] shard=$i gpu=${devices[$i]} log=$file"
  CUDA_VISIBLE_DEVICES="${devices[$i]}" "${cmd[@]}" worker "${args[@]}" --shard "$i" >"$file" 2>&1 &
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
  echo "Incomplete or worker error. Inspect logs, then run again with the same RUN_NAME and REPEATS."
fi
exit "$rc"
