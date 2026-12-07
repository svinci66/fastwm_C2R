#!/usr/bin/env bash
# Parallel multi-GPU Clean replay/registration for all remaining tasks (up to 50).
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

PY="$VLM_WAM_FASTWAM_PYTHON"
NUM_GPUS="${NUM_GPUS:-$(nvidia-smi -L | wc -l)}"
LOG_DIR="$WORK_DIR/runs/logs/prepare_50tasks"
mkdir -p "$LOG_DIR"
cd "$KIT_DIR"

echo "=== Planning remaining Clean replay tasks across $NUM_GPUS GPUs ==="
mapfile -t SHARDS < <("$PY" - "$VLM_WAM_CONFIG" "$NUM_GPUS" <<'PY'
import json, sys
from collections import Counter
from pathlib import Path
from kit_config import load_config
from data_tools.protocol import task_names

cfg = load_config(sys.argv[1])
ngpu = int(sys.argv[2])
paths = cfg["paths"]
all_tasks = task_names(paths["clean_data_root"], paths["robotwin_root"], require_all=True)

done = Counter()
splits = paths["prepared_dir"] / "splits.jsonl"
if splits.is_file():
    for line in splits.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            done[row["task"]] += 1

todo = [t for t in all_tasks if done[t] < 50]
print(f"STATUS total=50 already_complete={50 - len(todo)} todo={len(todo)}", file=sys.stderr)
for g in range(ngpu):
    shard = todo[g::ngpu]
    print(" ".join(shard))
PY
)

pids=()
gpus_used=()
for g in "${!SHARDS[@]}"; do
  shard="${SHARDS[$g]}"
  if [[ -z "$shard" ]]; then
    continue
  fi
  read -r -a tasks <<< "$shard"
  log_file="$LOG_DIR/gpu${g}.log"
  echo "[GPU $g] ${#tasks[@]} tasks -> $log_file : ${tasks[*]}"
  CUDA_VISIBLE_DEVICES="$g" "$PY" -B -m data_tools.prepare replay --config "$VLM_WAM_CONFIG" --tasks "${tasks[@]}" > "$log_file" 2>&1 &
  pids+=("$!")
  gpus_used+=("$g")
done

if [[ "${#pids[@]}" -eq 0 ]]; then
  echo "All 50 tasks already have 50/50 episodes in $WORK_DIR/runs/prepared."
else
  echo "Launched ${#pids[@]} GPU workers. Monitor with: tail -f $LOG_DIR/gpu0.log"
  failed=0
  for i in "${!pids[@]}"; do
    if ! wait "${pids[$i]}"; then
      echo "[ERROR] GPU ${gpus_used[$i]} failed! Check $LOG_DIR/gpu${gpus_used[$i]}.log" >&2
      failed=1
    else
      echo "[DONE]  GPU ${gpus_used[$i]} finished cleanly."
    fi
  done
  if [[ "$failed" -ne 0 ]]; then
    echo "Some shards failed; re-running this script will automatically resume only unfinished tasks." >&2
    exit 1
  fi
fi

"$PY" - "$VLM_WAM_CONFIG" <<'PY'
import json, sys
from collections import Counter
from kit_config import load_config

cfg = load_config(sys.argv[1])
prep = cfg["paths"]["prepared_dir"]
tasks = Counter()
for line in (prep / "manifest.jsonl").read_text().splitlines():
    if line.strip():
        r = json.loads(line)
        tasks[(r["task"], r["split"])] += 1
uniq = sorted({t for t, _ in tasks})
train_frames = sum(v for (_, s), v in tasks.items() if s == "train")
hold_frames = sum(v for (_, s), v in tasks.items() if s == "holdout")
print(f"PREPARED_READY | eligible_tasks={len(uniq)}/50 | train_frames={train_frames} | holdout_frames={hold_frames}")
if len(uniq) != 50:
    raise SystemExit(f"Expected 50 eligible tasks, got {len(uniq)}")
PY
