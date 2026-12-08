#!/usr/bin/env bash
# Parallel multi-GPU Clean replay/registration for all remaining tasks (up to 50).
# Skips redundant cuRobo planner warmup during need_plan=False replay (50x faster),
# retries previously failed non-eligible tasks once with updated tolerances, and
# never lets a single mismatched task block sibling tasks.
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
PROCS_PER_GPU="${PROCS_PER_GPU:-3}"
MIN_ELIGIBLE_TASKS="${MIN_ELIGIBLE_TASKS:-45}"
TOTAL_WORKERS=$((NUM_GPUS * PROCS_PER_GPU))
LOG_DIR="$WORK_DIR/runs/logs/prepare_50tasks"
mkdir -p "$LOG_DIR"
cd "$KIT_DIR"

export VLM_WAM_SKIP_REPLAY_PLANNER="${VLM_WAM_SKIP_REPLAY_PLANNER:-1}"
export VLM_WAM_ALLOW_PARTIAL_TASKS=1

echo "=== Planning remaining Clean replay tasks across $NUM_GPUS GPUs x $PROCS_PER_GPU procs ($TOTAL_WORKERS workers) ==="
mapfile -t SHARDS < <("$PY" - "$VLM_WAM_CONFIG" "$TOTAL_WORKERS" <<'PY'
import json, sys
from pathlib import Path
from kit_config import load_config
from data_tools.protocol import task_names

cfg = load_config(sys.argv[1])
nworkers = int(sys.argv[2])
paths = cfg["paths"]
prep = paths["prepared_dir"]
all_tasks = task_names(paths["clean_data_root"], paths["robotwin_root"], require_all=True)

# One-time retry cleanup for tasks that previously completed 50 eps under old strict mae=3/unsorted glob
retry_marker = prep / ".v2_mae5_glob_retried"
cleared = []
if not retry_marker.is_file():
    for t in all_tasks:
        tdir = prep / "episodes" / t
        if not tdir.is_dir():
            continue
        files = list(tdir.glob("e*/registration.json"))
        tr = ho = 0
        failed_files = []
        for f in files:
            d = json.loads(f.read_text())
            if d.get("passed"):
                if d.get("split") == "train":
                    tr += 1
                else:
                    ho += 1
            else:
                failed_files.append(f)
        if not (len(files) == 50 and tr >= 36 and ho >= 1) and failed_files:
            for f in failed_files:
                f.unlink(missing_ok=True)
            cleared.append((t, len(failed_files)))
    retry_marker.parent.mkdir(parents=True, exist_ok=True)
    retry_marker.write_text(json.dumps(cleared) + "\n")
    if cleared:
        print(f"RETRY_CLEANUP cleared failed episodes for re-check: {cleared}", file=sys.stderr)

todo = []
for t in all_tasks:
    tdir = prep / "episodes" / t
    cnt = len(list(tdir.glob("e*/registration.json"))) if tdir.is_dir() else 0
    if cnt < 50:
        todo.append(t)

print(f"STATUS total=50 already_50eps={50 - len(todo)} todo={len(todo)} tasks={todo}", file=sys.stderr)
for w in range(nworkers):
    shard = todo[w::nworkers]
    print(" ".join(shard))
PY
)

pids=()
labels=()
for w in "${!SHARDS[@]}"; do
  shard="${SHARDS[$w]}"
  if [[ -z "$shard" ]]; then
    continue
  fi
  gpu=$((w % NUM_GPUS))
  slot=$((w / NUM_GPUS))
  read -r -a tasks <<< "$shard"
  log_file="$LOG_DIR/gpu${gpu}_slot${slot}.log"
  echo "[GPU $gpu slot $slot] ${#tasks[@]} tasks -> $log_file : ${tasks[*]}"
  CUDA_VISIBLE_DEVICES="$gpu" "$PY" -B -m data_tools.prepare replay --config "$VLM_WAM_CONFIG" --tasks "${tasks[@]}" > "$log_file" 2>&1 &
  pids+=("$!")
  labels+=("gpu${gpu}_slot${slot}")
done

if [[ "${#pids[@]}" -eq 0 ]]; then
  echo "All 50 tasks already have 50/50 episodes in $WORK_DIR/runs/prepared."
else
  echo "Launched ${#pids[@]} workers. Monitor with: tail -f $LOG_DIR/gpu0_slot0.log"
  failed=0
  for i in "${!pids[@]}"; do
    if ! wait "${pids[$i]}"; then
      echo "[ERROR] Worker ${labels[$i]} failed! Tail of $LOG_DIR/${labels[$i]}.log:" >&2
      tail -n 25 "$LOG_DIR/${labels[$i]}.log" >&2 || true
      failed=1
    else
      echo "[DONE]  Worker ${labels[$i]} finished cleanly."
    fi
  done
  if [[ "$failed" -ne 0 ]]; then
    echo "Some shards failed; re-running this script will automatically resume only unfinished tasks." >&2
    exit 1
  fi
fi

"$PY" - "$VLM_WAM_CONFIG" "$MIN_ELIGIBLE_TASKS" <<'PY'
import json, sys
from collections import Counter
from kit_config import load_config
from data_tools.manifest import reindex
from data_tools.protocol import task_names

cfg = load_config(sys.argv[1])
min_tasks = int(sys.argv[2])
prep = cfg["paths"]["prepared_dir"]
reindex(prep)

all_tasks = task_names(cfg["paths"]["clean_data_root"], cfg["paths"]["robotwin_root"], require_all=True)
tasks = Counter()
for line in (prep / "manifest.jsonl").read_text().splitlines():
    if line.strip():
        r = json.loads(line)
        tasks[(r["task"], r["split"])] += 1
uniq = sorted({t for t, _ in tasks})
missing = sorted(set(all_tasks) - set(uniq))
train_frames = sum(v for (_, s), v in tasks.items() if s == "train")
hold_frames = sum(v for (_, s), v in tasks.items() if s == "holdout")
print(f"PREPARED_READY | eligible_tasks={len(uniq)}/50 | train_frames={train_frames} | holdout_frames={hold_frames}")
if missing:
    print(f"INELIGIBLE_TASKS ({len(missing)}): {missing}")
if len(uniq) < min_tasks:
    raise SystemExit(f"Expected at least {min_tasks} eligible tasks, got {len(uniq)}")
PY
