#!/usr/bin/env bash
# 8-GPU DDP training launcher with recommended 50-task presets.
# Usage:
#   bash server_scripts/run_8gpu_train.sh baseline [extra train_ddp args...]
#   EXTERNAL_BG_DIR=/path/to/dtd bash server_scripts/run_8gpu_train.sh wide_bg [extra args...]
#   EXTERNAL_BG_DIR=/path/to/dtd bash server_scripts/run_8gpu_train.sh bg [extra args...]
#   bash server_scripts/run_8gpu_train.sh ablation_b0 [extra args...]
set -euo pipefail

PRESET="${1:-baseline}"
if [[ $# -gt 0 ]]; then shift; fi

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

export NPROC_PER_NODE="${NPROC_PER_NODE:-$(nvidia-smi -L | wc -l)}"
export VLM_WAM_QWEN_BATCH="${VLM_WAM_QWEN_BATCH:-8}"
export VLM_WAM_MEM_CLEAN_CACHE="${VLM_WAM_MEM_CLEAN_CACHE:-1}"
GBATCH="${GLOBAL_BATCH:-64}"
WORKERS="${DATA_WORKERS:-4}"
if [[ -z "${EXPECTED_TASKS:-}" ]]; then
  EXPECTED_TASKS="$("$VLM_WAM_FASTWAM_PYTHON" - "$WORK_DIR/runs/prepared/manifest.jsonl" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
tasks = {json.loads(l)["task"] for l in p.read_text().splitlines() if l.strip()}
print(len(tasks))
PY
)"
fi
echo "Resolved EXPECTED_TASKS=$EXPECTED_TASKS"

case "$PRESET" in
  baseline)
    ARGS=(--mode M1+ --expected_tasks "$EXPECTED_TASKS" --global_batch "$GBATCH" --workers "$WORKERS" --run_name mt_m1_50t_base)
    ;;
  bg)
    : "${EXTERNAL_BG_DIR:?Set EXTERNAL_BG_DIR to a natural texture/image directory (e.g., DTD or COCO)}"
    ARGS=(--mode M1+ --expected_tasks "$EXPECTED_TASKS" --global_batch "$GBATCH" --workers "$WORKERS" --external_bg_dir "$EXTERNAL_BG_DIR" --run_name mt_m1_50t_bg)
    ;;
  wide)
    ARGS=(--mode M1+ --expected_tasks "$EXPECTED_TASKS" --global_batch "$GBATCH" --workers "$WORKERS" --refiner_channels 96 --ff_widths 1536 1536 --run_name mt_m1_50t_wide)
    ;;
  wide_bg)
    : "${EXTERNAL_BG_DIR:?Set EXTERNAL_BG_DIR to a natural texture/image directory (e.g., DTD or COCO)}"
    ARGS=(--mode M1+ --expected_tasks "$EXPECTED_TASKS" --global_batch "$GBATCH" --workers "$WORKERS" --refiner_channels 96 --ff_widths 1536 1536 --external_bg_dir "$EXTERNAL_BG_DIR" --run_name mt_m1_50t_wide_bg)
    ;;
  v2)
    : "${EXTERNAL_BG_DIR:?Set EXTERNAL_BG_DIR to a natural texture/image directory (e.g., external_bg)}"
    EXP_TASK="${EXPOSURES_PER_TASK:-11520}"
    ARGS=(--mode M1+ --expected_tasks "$EXPECTED_TASKS" --exposures_per_task "$EXP_TASK" --global_batch "$GBATCH" --workers "$WORKERS" --model_width 384 --num_blocks 4 --ff_widths 1536 --refiner_channels 128 --refiner_layers 3 --shallow_gate --shallow_dim 192 --aug_profile v2 --lr 0.0003 --final_lr 0.000015 --external_bg_dir "$EXTERNAL_BG_DIR" --run_name mt_m1_50t_v2)
    ;;
  v3)
    : "${EXTERNAL_BG_DIR:?Set EXTERNAL_BG_DIR to a natural texture/image directory (e.g., external_bg)}"
    EXP_TASK="${EXPOSURES_PER_TASK:-14400}"
    ARGS=(--mode M1+ --expected_tasks "$EXPECTED_TASKS" --exposures_per_task "$EXP_TASK" --global_batch "$GBATCH" --workers "$WORKERS" --model_width 384 --num_blocks 4 --ff_widths 1536 --refiner_channels 128 --refiner_layers 3 --shallow_gate --spatial_gate --dual_shallow --shallow_dim 192 --gate_loss_weight 0.05 --gate_pos_weight 2.0 --ema_decay 0.999 --aug_profile v3 --lr 0.0003 --final_lr 0.000015 --external_bg_dir "$EXTERNAL_BG_DIR" --run_name mt_m1_50t_v3)
    ;;
  ablation_b0)
    ARGS=(--mode B0+ --expected_tasks "$EXPECTED_TASKS" --global_batch "$GBATCH" --workers "$WORKERS" --run_name mt_b0_50t_base)
    ;;
  ablation_b0_v3)
    : "${EXTERNAL_BG_DIR:?Set EXTERNAL_BG_DIR to a natural texture/image directory (e.g., external_bg)}"
    EXP_TASK="${EXPOSURES_PER_TASK:-14400}"
    ARGS=(--mode B0+ --expected_tasks "$EXPECTED_TASKS" --exposures_per_task "$EXP_TASK" --global_batch "$GBATCH" --workers "$WORKERS" --model_width 384 --num_blocks 4 --ff_widths 1536 --refiner_channels 128 --refiner_layers 3 --ema_decay 0.999 --aug_profile v3 --lr 0.0003 --final_lr 0.000015 --external_bg_dir "$EXTERNAL_BG_DIR" --run_name mt_b0_50t_v3)
    ;;
  *)
    echo "Unknown preset: $PRESET (choose: baseline | bg | wide | wide_bg | v2 | v3 | ablation_b0 | ablation_b0_v3)" >&2
    exit 2
    ;;
esac

cd "$KIT_DIR"
echo "=== Launching 50-task DDP preset=$PRESET on NPROC_PER_NODE=$NPROC_PER_NODE ==="
echo "Args: ${ARGS[*]} $*"
exec ./launch_ddp.sh --config "$VLM_WAM_CONFIG" "${ARGS[@]}" "$@"
