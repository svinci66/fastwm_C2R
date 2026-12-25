#!/usr/bin/env bash
# Staged by run_noext_8gpu.sh. Keep its lock through training and both evaluation stages.
set -euo pipefail
S="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
[[ "$S" == "$WORK_DIR/runs/v3_noext_20261225_8gpu" && /proc/$$/fd/9 -ef "$S/.run.lock" ]] || {
    echo "Use server_scripts/run_noext_8gpu.sh in the server checkout." >&2
    exit 2
}
if [[ "${1:-}" != --preflight ]]; then python3 -B server_scripts/bootstrap_container.py; fi
if [[ ! -s "$WORK_DIR/activate.sh" ]]; then
    echo "Missing activate.sh. Run python3 server_scripts/bootstrap_container.py in the repo." >&2
    exit 1
fi
source "$WORK_DIR/activate.sh"
unset EXTERNAL_BG_DIR
export VLM_WAM_EXTERNAL_BG_DIR='' VLM_WAM_FEATURE_CACHE_DIR=''
export VLM_WAM_OUTPUT_DIR="$S" VLM_WAM_PREPARED_DIR="$WORK_DIR/runs/prepared"
export NUM_GPUS=8 NPROC_PER_NODE=8 NNODES=1 NCCL_NVLS_ENABLE=0
export VLM_WAM_MEM_CLEAN_CACHE=1 VLM_WAM_QWEN_BATCH=8
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export PROCS_PER_GPU=3 VLM_WAM_FIXED_PANEL_DIR="$S/random_panel" VLM_WAM_STEP_LIMIT_SCALE=1.0 VLM_WAM_EVAL_CONTINUE=1
cd "$S/code"
py="$VLM_WAM_FASTWAM_PYTHON"
verify="$S/code/vlm_wam_50task_kit/noext.py"
ck="$S/training/mt_m1_50t_v3_noext/checkpoints/step_010350.pt"
if [[ "${1:-}" == --preflight ]]; then
    export CUDA_VISIBLE_DEVICES=''
    "$py" -B "$verify" cpu
    "$py" -B "$S/panel.py" prepare
    echo "[noext] CPU PREFLIGHT PASSED. No training started."
    exit 0
fi

# Keep the allocation's device order, including GPU UUIDs.
IFS=, read -r -a devices <<< "${CUDA_VISIBLE_DEVICES-0,1,2,3,4,5,6,7}"
if (( ${#devices[@]} < NUM_GPUS )); then
    echo "Expected eight visible GPUs. CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-}" >&2
    exit 1
fi
selected="$(IFS=,; echo "${devices[*]:0:8}")"
export CUDA_VISIBLE_DEVICES="$selected" VLM_WAM_EVAL_GPUS="$selected"
echo "[noext] GPUs=$selected global_batch=64 local_batch=8 external_bg_dir=None"
echo "[noext] CUBLAS_WORKSPACE_CONFIG=${CUBLAS_WORKSPACE_CONFIG-unset}"
if [[ ! -s "$ck" ]]; then
    log="$S/nccl_$(date +%Y%m%d_%H%M%S)_$$.log"
    echo "[noext] Testing eight GPUs. Log: $log"
    if ! NCCL_DEBUG=INFO timeout -k 15s 180s "$py" -B -m torch.distributed.run --standalone \
        --nnodes 1 --nproc_per_node 8 server_scripts/d1/check_nccl.py >"$log" 2>&1; then
        grep -E 'CUDA OK|NCCL WARN|Cuda failure|RuntimeError|DistBackendError' "$log" | tail -n 24 || true
        tail -n 20 "$log"
        echo "[noext] NCCL failed before training. See $log" >&2
        exit 1
    fi
    grep -F '[noext] NCCL PASS ranks=8 sum=36 NVLS=0' "$log"
fi
"$py" -B "$S/panel.py" prepare
if [[ ! -s "$ck" ]]; then
    "$py" -B "$verify" pre
    echo "[noext] $(date -Is) Training through step 10350"
    bash "$S/train.sh"
fi
"$py" -B "$verify" post

for count in 8 20; do
    for attempt in 1 2 3; do
        if "$py" -B "$S/panel.py" ready --count "$count"; then break; else rc=$?; fi
        if (( rc != 3 )); then exit "$rc"; fi
        if (( attempt == 3 )); then
            echo "[noext] Incomplete panel at n=$count. Rerun server_scripts/run_noext_8gpu.sh to resume." >&2
            exit 1
        fi
        echo "[noext] $(date -Is) Random 50 x $count, attempt $attempt, full horizons"
        if ! EVAL_TAG="${S##*/}/n${count}_${attempt}_$(date +%s)" \
            bash server_scripts/run_8gpu_eval.sh --mode MT-M1+ --head-checkpoint "$ck" \
            --tasks all --domains random --episodes "$count" --start-seed 100000 --shard-plan "$S/shards_n$count.json"; then
            echo "[noext] Evaluation returned an error. Checking all episode files before continuing." >&2
        fi
    done
    "$py" -B "$S/panel.py" compare --count "$count"
done
echo "[noext] $(date -Is) Complete $S/v3_vs_noext.json"
