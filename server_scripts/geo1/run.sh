#!/usr/bin/env bash
# Isolated V3 geometry trial, four or eight H20 GPUs on one node. Rerun to resume.
set -euo pipefail
if (( $# > 1 )) || [[ $# == 1 && "$1" != --preflight ]]; then
    echo "Usage: bash run.sh [--preflight]" >&2
    exit 2
fi
S="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
export WORK_DIR="$(cd "$S/../.." && pwd -P)"
case "$S" in
    "$WORK_DIR/runs/v3_geometry_20261223") gpus=4 ;;
    "$WORK_DIR/runs/v3_geometry_20261223_8gpu") gpus=8 ;;
    *) echo "Unexpected job directory $S" >&2; exit 2 ;;
esac
exec 9>>"$S/.run.lock"
flock -n 9 || { echo "This geometry run is already active." >&2; exit 75; }
exec > >(tee -a "$S/run.log") 2>&1
date -Is
cd "$WORK_DIR/repo"
(cd "$S" && sha256sum -c files.sha256)
python3 -B "$S/prepare.py"
if [[ "${1:-}" != --preflight ]]; then python3 -B server_scripts/bootstrap_container.py; fi
source "$WORK_DIR/activate.sh"
export NPROC_PER_NODE="$gpus" NNODES=1 NCCL_NVLS_ENABLE=0
export VLM_WAM_OUTPUT_DIR="$S" VLM_WAM_PREPARED_DIR="$WORK_DIR/runs/prepared"
export EXTERNAL_BG_DIR="$WORK_DIR/assets/external_bg" VLM_WAM_STEP_LIMIT_SCALE=1.0
export VLM_WAM_FIXED_PANEL_DIR="$S/random_panel" VLM_WAM_EVAL_CONTINUE=1
export NUM_GPUS="$gpus" PROCS_PER_GPU=3 EXPECTED_TASKS=46 EXPOSURES_PER_TASK=14400 GLOBAL_BATCH=64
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
# Keep the container's device order, including GPU UUIDs. Never silently
# replace a restricted allocation with host device numbers.
IFS=, read -r -a devices <<< "${CUDA_VISIBLE_DEVICES-0,1,2,3,4,5,6,7}"
if (( ${#devices[@]} < gpus )); then
    echo "[geo1] Expected $gpus GPUs in one container, CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-}" >&2
    exit 1
fi
selected="$(IFS=,; echo "${devices[*]:0:gpus}")"
export CUDA_VISIBLE_DEVICES="$selected" VLM_WAM_EVAL_GPUS="$selected"
echo "[geo1] GPUs=$selected global_batch=$GLOBAL_BATCH local_batch=$((GLOBAL_BATCH/gpus)) eval_shards=$((gpus*PROCS_PER_GPU))"
if [[ ! -s "$ck" ]]; then
    log="$S/nccl_$(date +%Y%m%d_%H%M%S)_$$.log"
    echo "[geo1] Testing $gpus GPUs with NCCL_NVLS_ENABLE=$NCCL_NVLS_ENABLE. Log: $log"
    if ! NCCL_DEBUG=INFO timeout -k 15s 180s "$py" -B -m torch.distributed.run --standalone \
        --nnodes 1 --nproc_per_node "$gpus" "$S/check_nccl.py" >"$log" 2>&1; then
        grep -E 'CUDA OK|NCCL WARN|Cuda failure|RuntimeError|DistBackendError' "$log" | tail -n 24 || true
        tail -n 20 "$log"
        echo "[geo1] NCCL check failed before training. For CUDA 802 with NVLS disabled, try another node or ask the platform team to check the driver, Fabric Manager and NVSwitch. See $log" >&2
        exit 1
    fi
    grep -F "[geo1] NCCL PASS ranks=$gpus " "$log"
fi
"$py" -B "$S/panel.py" prepare
"$py" -B "$S/verify.py" pre
if [[ ! -s "$ck" ]]; then
    test -r "$VLM_WAM_PREPARED_DIR/manifest.jsonl"
    test -d "$EXTERNAL_BG_DIR"
    resume=()
    if [[ -f "$out/latest.json" ]]; then resume=(--resume latest); fi
    echo "[geo1] $(date -Is) Training $name through step 10350"
    bash server_scripts/run_8gpu_train.sh v3 --run_name "$name" --seed 17 --checkpoint_every 3450 "${resume[@]}"
fi
test -s "$ck"
"$py" -B "$S/verify.py" post

for count in 8 20; do
    # A successful worker exit can still leave a missing episode on the share.
    # Check actual files before the first launch and after each of two attempts.
    for attempt in 1 2 3; do
        if "$py" -B "$S/panel.py" ready --count "$count"; then break; else rc=$?; fi
        if (( rc != 3 )); then exit "$rc"; fi
        if (( attempt == 3 )); then
            echo "[geo1] Incomplete evaluation at n=$count. Rerun run.sh to resume the same seeds." >&2
            exit 1
        fi
        echo "[geo1] $(date -Is) Random 50 x $count, attempt $attempt, full horizons"
        if ! EVAL_TAG="${S##*/}/n${count}_${attempt}_$(date +%s)" \
            bash server_scripts/run_8gpu_eval.sh --mode MT-M1+ --head-checkpoint "$ck" \
            --tasks all --domains random --episodes "$count" --start-seed 100000 --shard-plan "$S/shards_n$count.json"; then
            echo "[geo1] Evaluation returned an error. Checking all episode files before continuing." >&2
        fi
    done
    "$py" -B "$S/panel.py" compare --count "$count"
done
echo "[geo1] $(date -Is) Complete $S/v3_vs_geo1.json"
