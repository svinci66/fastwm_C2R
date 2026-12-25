#!/usr/bin/env bash
# Use V3 A's settings directly. Its legacy preset requires a nonempty EXTERNAL_BG_DIR.
set -euo pipefail
S="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
cd "$S/code/vlm_wam_50task_kit"
unset EXTERNAL_BG_DIR
export VLM_WAM_EXTERNAL_BG_DIR='' VLM_WAM_FEATURE_CACHE_DIR=''
name=mt_m1_50t_v3_noext
resume=()
out="$S/training/$name"
if [[ -f "$out/latest.json" ]]; then
    resume=(--resume latest)
elif [[ -e "$out/recovery.pt" || -d "$out/checkpoints" ]]; then
    echo "Missing latest.json. Preserving existing NoExt checkpoints in $out." >&2
    exit 1
fi
exec ./launch_ddp.sh --config "$VLM_WAM_CONFIG" --run_name "$name" \
    --mode M1+ --seed 17 --expected_tasks 46 --exposures_per_task 14400 \
    --global_batch 64 --workers "${DATA_WORKERS:-4}" --checkpoint_every 3450 \
    --model_width 384 --num_blocks 4 --ff_widths 1536 --refiner_channels 128 --refiner_layers 3 \
    --shallow_gate --spatial_gate --dual_shallow --shallow_dim 192 \
    --gate_loss_weight 0.05 --gate_pos_weight 2.0 --ema_decay 0.999 \
    --aug_profile v3 --lr 0.0003 --final_lr 0.000015 "${resume[@]}"
