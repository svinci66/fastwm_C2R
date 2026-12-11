#!/usr/bin/env bash
# End-to-end foreground multi-GPU batch-job pipeline (works on 4x H20 or 8x H20):
#   Stage 1: Offline system library restore + site.yaml refresh (~5s, 0 internet)
#   Stage 2: Multi-GPU parallel 50-task Clean replay registration (skips completed tasks)
#   Stage 3: 15s batched Qwen parity & speedup self-check (auto-fallback to batch=1 on mismatch)
#   Stage 4: Multi-GPU DDP 50-task training (auto-resume; skips if final ckpt exists)
#   Stage 5: Multi-GPU sharded Random closed-loop evaluation (default 20 ep/task across all 50 tasks)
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

export PRESET="${PRESET:-baseline}"
export GLOBAL_BATCH="${GLOBAL_BATCH:-64}"
export PREPARE_PROCS_PER_GPU="${PREPARE_PROCS_PER_GPU:-3}"
export EVAL_PROCS_PER_GPU="${EVAL_PROCS_PER_GPU:-3}"
export EVAL_DOMAINS="${EVAL_DOMAINS:-random}"
export EVAL_EPISODES="${EVAL_EPISODES:-20}"
export VLM_WAM_STEP_LIMIT_SCALE="${VLM_WAM_STEP_LIMIT_SCALE:-0.65}"
export VLM_WAM_QWEN_BATCH="${VLM_WAM_QWEN_BATCH:-8}"
export VLM_WAM_MEM_CLEAN_CACHE="${VLM_WAM_MEM_CLEAN_CACHE:-1}"
export DATA_WORKERS="${DATA_WORKERS:-4}"

case "$PRESET" in
  baseline)       RUN_NAME="mt_m1_50t_base";    EVAL_MODE="MT-M1+"; DEFAULT_EXP=5760  ;;
  bg)             RUN_NAME="mt_m1_50t_bg";      EVAL_MODE="MT-M1+"; DEFAULT_EXP=5760  ;;
  wide)           RUN_NAME="mt_m1_50t_wide";    EVAL_MODE="MT-M1+"; DEFAULT_EXP=5760  ;;
  wide_bg)        RUN_NAME="mt_m1_50t_wide_bg"; EVAL_MODE="MT-M1+"; DEFAULT_EXP=5760  ;;
  v2)             RUN_NAME="mt_m1_50t_v2";      EVAL_MODE="MT-M1+"; DEFAULT_EXP=11520 ;;
  v3)             RUN_NAME="mt_m1_50t_v3";      EVAL_MODE="MT-M1+"; DEFAULT_EXP=14400 ;;
  ablation_b0)    RUN_NAME="mt_b0_50t_base";    EVAL_MODE="MT-B0+"; DEFAULT_EXP=5760  ;;
  ablation_b0_v3) RUN_NAME="mt_b0_50t_v3";      EVAL_MODE="MT-B0+"; DEFAULT_EXP=14400 ;;
  *) echo "Unknown PRESET=$PRESET" >&2; exit 2 ;;
esac
export EXPOSURES_PER_TASK="${EXPOSURES_PER_TASK:-$DEFAULT_EXP}"

echo "===================================================================="
echo "VLM-WAM 50-Task Pipeline | PRESET=$PRESET | RUN_NAME=$RUN_NAME"
echo "GPUs detected: $(nvidia-smi -L | wc -l) | GLOBAL_BATCH=$GLOBAL_BATCH"
echo "NVIDIA_DRIVER_CAPABILITIES=${NVIDIA_DRIVER_CAPABILITIES:-unset} | nvidia_icd=$(ls /etc/vulkan/icd.d/nvidia_icd.json 2>/dev/null || echo MISSING)"
echo "===================================================================="

echo -e "\n>>> [Stage 1/5] Offline Container Bootstrap & Site Refresh"
python3 "$SCRIPT_DIR/bootstrap_container.py"
# shellcheck disable=SC1090
source "$WORK_DIR/activate.sh"

if [[ "$PRESET" == "wide_bg" || "$PRESET" == "bg" || "$PRESET" == "v2" || "$PRESET" == "v3" || "$PRESET" == "ablation_b0_v3" ]]; then
  export EXTERNAL_BG_DIR="${EXTERNAL_BG_DIR:-$WORK_DIR/assets/external_bg}"
  echo -e "\n>>> [Stage 1.5/5] Preparing Curated Natural Texture Bank ($EXTERNAL_BG_DIR)"
  "$VLM_WAM_FASTWAM_PYTHON" -B "$SCRIPT_DIR/prepare_external_bg.py"
fi

echo -e "\n>>> [Stage 2/5] Multi-GPU 50-Task Clean Replay Registration"
PROCS_PER_GPU="$PREPARE_PROCS_PER_GPU" bash "$SCRIPT_DIR/run_8gpu_prepare.sh"

echo -e "\n>>> [Stage 3/5] Batched Qwen Parity & Speedup Check (batch=$VLM_WAM_QWEN_BATCH)"
if [[ "$EVAL_MODE" == "MT-M1+" && "$VLM_WAM_QWEN_BATCH" -gt 1 ]]; then
  QWEN_DUAL=0
  if [[ "$PRESET" == "v3" ]]; then QWEN_DUAL=1; fi
  if CUDA_VISIBLE_DEVICES=0 VLM_WAM_DUAL_SHALLOW="$QWEN_DUAL" "$VLM_WAM_FASTWAM_PYTHON" -B "$SCRIPT_DIR/verify_qwen_batch.py"; then
    echo "Using batched Qwen forward: VLM_WAM_QWEN_BATCH=$VLM_WAM_QWEN_BATCH (dual_shallow=$QWEN_DUAL)"
  else
    echo "[WARN] Batched Qwen parity check failed; safely falling back to VLM_WAM_QWEN_BATCH=1"
    export VLM_WAM_QWEN_BATCH=1
  fi
fi

ELIGIBLE_TASKS="$("$VLM_WAM_FASTWAM_PYTHON" - "$WORK_DIR/runs/prepared/manifest.jsonl" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
tasks = {json.loads(l)["task"] for l in p.read_text().splitlines() if l.strip()}
print(len(tasks))
PY
)"
export EXPECTED_TASKS="$ELIGIBLE_TASKS"
FINAL_STEP=$((ELIGIBLE_TASKS * EXPOSURES_PER_TASK / GLOBAL_BATCH))
CKPT_DIR="$WORK_DIR/runs/training/$RUN_NAME"
FINAL_CKPT="$(printf "%s/checkpoints/step_%06d.pt" "$CKPT_DIR" "$FINAL_STEP")"

echo -e "\n>>> [Stage 4/5] Multi-GPU ${ELIGIBLE_TASKS}-Task DDP Training (target: $FINAL_CKPT)"
if [[ -f "$FINAL_CKPT" ]]; then
  echo "Final checkpoint already exists ($FINAL_CKPT); skipping training."
else
  TRAIN_EXTRA=()
  if [[ -f "$CKPT_DIR/latest.json" ]]; then
    echo "Resuming from existing $CKPT_DIR/latest.json ..."
    TRAIN_EXTRA+=(--resume)
  fi
  bash "$SCRIPT_DIR/run_8gpu_train.sh" "$PRESET" "${TRAIN_EXTRA[@]}"
fi

if [[ "${SKIP_EVAL:-0}" == "1" ]]; then
  echo -e "\n>>> [Stage 5/5] Evaluation Skipped (SKIP_EVAL=1)"
  exit 0
fi

echo -e "\n>>> [Stage 5/5] Multi-GPU 50-Task Closed-Loop Evaluation ($EVAL_DOMAINS, $EVAL_EPISODES ep/task)"
read -r -a DOM_ARGS <<< "$EVAL_DOMAINS"
PROCS_PER_GPU="$EVAL_PROCS_PER_GPU" EVAL_TAG="${RUN_NAME}_${EVAL_EPISODES}ep" \
  bash "$SCRIPT_DIR/run_8gpu_eval.sh" \
  --mode "$EVAL_MODE" \
  --head-checkpoint "$FINAL_CKPT" \
  --domains "${DOM_ARGS[@]}" \
  --episodes "$EVAL_EPISODES"

echo -e "\n===================================================================="
echo "PIPELINE COMPLETE! Final checkpoint: $FINAL_CKPT"
echo "===================================================================="
