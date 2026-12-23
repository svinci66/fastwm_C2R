#!/usr/bin/env bash
# Isolated V3 geometry trial, four H20 GPUs on one node. Rerun to resume.
set -euo pipefail
if (( $# > 1 )) || [[ $# == 1 && "$1" != --preflight ]]; then
    echo "Usage: bash run.sh [--preflight]" >&2
    exit 2
fi
S="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
export WORK_DIR="$(cd "$S/../.." && pwd -P)"
[[ "$S" == "$WORK_DIR/runs/v3_geometry_20261223" ]] || { echo "Unexpected job directory $S" >&2; exit 2; }
exec 9>>"$S/.run.lock"
flock -n 9 || { echo "This geometry run is already active." >&2; exit 75; }
exec > >(tee -a "$S/run.log") 2>&1
date -Is
cd "$WORK_DIR/repo"
(cd "$S" && sha256sum -c files.sha256)
python3 -B "$S/prepare.py"
if [[ "${1:-}" != --preflight ]]; then python3 -B server_scripts/bootstrap_container.py; fi
source "$WORK_DIR/activate.sh"
export CUDA_VISIBLE_DEVICES=0,1,2,3 VLM_WAM_EVAL_GPUS=0,1,2,3 NPROC_PER_NODE=4 NNODES=1
export VLM_WAM_OUTPUT_DIR="$S" VLM_WAM_PREPARED_DIR="$WORK_DIR/runs/prepared"
export EXTERNAL_BG_DIR="$WORK_DIR/assets/external_bg" VLM_WAM_STEP_LIMIT_SCALE=1.0
export VLM_WAM_FIXED_PANEL_DIR="$S/random_panel" VLM_WAM_EVAL_CONTINUE=1
export NUM_GPUS=4 PROCS_PER_GPU=3 EXPECTED_TASKS=46 EXPOSURES_PER_TASK=14400 GLOBAL_BATCH=64
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
cd "$S/code"
py="$VLM_WAM_FASTWAM_PYTHON"
name=mt_m1_50t_v3_geo1
out="$S/training/$name"
ck="$out/checkpoints/step_010350.pt"
if [[ "${1:-}" == --preflight ]]; then
    export CUDA_VISIBLE_DEVICES=''
    "$py" -B "$S/verify.py" cpu
    "$py" -B "$S/panel.py" prepare
    echo "[geo1] CPU PREFLIGHT PASSED. No GPU job or training started."
    exit 0
fi
"$py" -B "$S/panel.py" prepare
"$py" -B "$S/verify.py" pre
if [[ ! -s "$ck" ]]; then
    test -r "$VLM_WAM_PREPARED_DIR/manifest.jsonl"
    test -d "$EXTERNAL_BG_DIR"
    "$py" -B -c 'import torch
if torch.cuda.device_count() != 4: raise SystemExit("Expected four visible GPUs")
print("[geo1] GPUs", [torch.cuda.get_device_name(i) for i in range(4)])'
    resume=()
    if [[ -f "$out/latest.json" ]]; then resume=(--resume latest); fi
    echo "[geo1] $(date -Is) Training $name through step 10350"
    bash server_scripts/run_8gpu_train.sh v3 --run_name "$name" --seed 17 --checkpoint_every 3450 "${resume[@]}"
fi
test -s "$ck"
"$py" -B "$S/verify.py" post

for count in 8 20; do
    for attempt in 1 2; do
        if "$py" -B "$S/panel.py" ready --count "$count"; then break; else rc=$?; fi
        if (( rc != 3 )); then exit "$rc"; fi
        echo "[geo1] $(date -Is) Random 50 x $count, attempt $attempt, full horizons"
        if EVAL_TAG="v3_geometry_20261223/n${count}_${attempt}_$(date +%s)" \
            bash server_scripts/run_8gpu_eval.sh --mode MT-M1+ --head-checkpoint "$ck" \
            --tasks all --domains random --episodes "$count" --start-seed 100000 --shard-plan "$S/shards_n$count.json"; then
            break
        fi
        if (( attempt == 2 )); then
            echo "[geo1] Incomplete evaluation at n=$count. Rerun run.sh to resume the same seeds." >&2
            exit 1
        fi
        echo "[geo1] Retrying incomplete tasks. Results will be paired only after completion."
    done
    "$py" -B "$S/panel.py" compare --count "$count"
done
echo "[geo1] $(date -Is) Complete $S/v3_vs_geo1.json"
