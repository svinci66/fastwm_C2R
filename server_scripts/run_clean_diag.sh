#!/usr/bin/env bash
# Fast ~15-minute 12-task Clean diagnostic on 4x H20 (12 shards = 1 task per shard, 10 Clean eps each).
# Separates: (A) capacity underfitting (Clean drops), (B) C2R visual domain gap (Clean high, Random low),
# and (C) frozen backbone ceiling (Clean itself low).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ -z "${SHARE_ROOT:-}" ]]; then
  for d in /data/share/*; do
    if [[ -d "$d/users/sj" ]]; then
      export SHARE_ROOT="$d"
      break
    fi
  done
fi
: "${SHARE_ROOT:?Set SHARE_ROOT}"
export WORK_DIR="${WORK_DIR:-$SHARE_ROOT/users/sj/vlm_wam_50task}"

echo ">>> [Diag] Offline Container Bootstrap"
python3 "$SCRIPT_DIR/bootstrap_container.py"
# shellcheck disable=SC1090
source "$WORK_DIR/activate.sh"

CKPT="${HEAD_CHECKPOINT:-$WORK_DIR/runs/training/mt_m1_50t_wide_bg/checkpoints/step_004140.pt}"
EPISODES="${EVAL_EPISODES:-10}"
PROCS="${EVAL_PROCS_PER_GPU:-3}"
DIAG_TASKS=(
  adjust_bottle
  open_laptop
  place_empty_cup
  place_can_basket
  rotate_qrcode
  place_mouse_pad
  put_object_cabinet
  move_can_pot
  lift_pot
  hanging_mug
  handover_mic
  handover_block
)

echo ">>> [Diag] Running 12-task Clean diagnostic ($EPISODES eps/task, PROCS_PER_GPU=$PROCS)"
echo "Checkpoint: $CKPT"
PROCS_PER_GPU="$PROCS" EVAL_TAG="clean_diag_12t_${EPISODES}ep" \
  bash "$SCRIPT_DIR/run_8gpu_eval.sh" \
  --mode MT-M1+ \
  --head-checkpoint "$CKPT" \
  --tasks "${DIAG_TASKS[@]}" \
  --domains clean \
  --episodes "$EPISODES"

echo -e "\n>>> [Diag] Clean vs Random Side-by-Side Comparison"
"$VLM_WAM_FASTWAM_PYTHON" - "$WORK_DIR" "$CKPT" "${DIAG_TASKS[@]}" <<'PY'
import hashlib, json, sys
from pathlib import Path

W = Path(sys.argv[1])
ckpt = Path(sys.argv[2])
tasks = sys.argv[3:]
h = hashlib.sha256(ckpt.read_bytes()).hexdigest()[:16]
tag = f"MT-M1+_{h}"

print(f"{'Task':24s} | {'Clean':>12s} | {'Random(20ep)':>14s} | Diagnosis")
print("-" * 78)
for t in tasks:
    c_files = sorted((W / "runs/evaluation").glob(f"*/{t}/clean/*/{tag}/[0-9]*.json"))
    r_files = sorted((W / "runs/evaluation").glob(f"*/{t}/random/*/{tag}/[0-9]*.json"))
    c_ok = sum(json.loads(p.read_text())["success"] for p in c_files)
    r_ok = sum(json.loads(p.read_text())["success"] for p in r_files)
    c_rate = c_ok / len(c_files) if c_files else -1.0
    r_rate = r_ok / len(r_files) if r_files else -1.0
    c_str = f"{c_ok:2d}/{len(c_files):2d} ({100*c_rate:4.0f}%)" if c_files else "N/A"
    r_str = f"{r_ok:2d}/{len(r_files):2d} ({100*r_rate:4.0f}%)" if r_files else "N/A"
    if c_rate >= 0.70 and r_rate <= 0.25:
        diag = "C2R domain/edge gap (V2 shallow gate + aug)"
    elif c_rate >= 0.0 and c_rate < 0.70 and r_rate < c_rate:
        diag = "Head capacity/underfit OR backbone ceiling"
    elif c_rate >= 0.70 and r_rate > 0.25:
        diag = "Moderate C2R drop (capacity + aug)"
    else:
        diag = "Check native Clean ceiling"
    print(f"{t:24s} | {c_str:>12s} | {r_str:>14s} | {diag}")
PY
