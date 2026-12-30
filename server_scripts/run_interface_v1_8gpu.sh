#!/usr/bin/env bash
# New package is a sibling of repo/. No checkout, activation file or historical result is modified.
set -euo pipefail
package="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
export WORK_DIR="$(dirname "$package")"
cd "$package"
if [[ -f SHA256SUMS ]]; then sha256sum --quiet -c SHA256SUMS; fi
if [[ ! -f "$WORK_DIR/activate.sh" ]]; then echo "Missing $WORK_DIR/activate.sh" >&2; exit 2; fi
source "$WORK_DIR/activate.sh"
[[ "$WORK_DIR" == "$(dirname "$package")" ]] || { echo "Wrong server workspace" >&2; exit 2; }
id="${INTERFACE_RUN_ID:-paper01}"
[[ "$id" =~ ^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$ ]] || { echo "Invalid run id" >&2; exit 2; }
out="$WORK_DIR/runs/interface_v1_$id"
[[ ! -L "$out" && ! -L "$WORK_DIR/runs" ]] || { echo "Refusing linked outputs" >&2; exit 2; }
export VLM_WAM_OUTPUT_DIR="$out" VLM_WAM_PREPARED_DIR="$WORK_DIR/runs/prepared"
export VLM_WAM_EXTERNAL_BG_DIR="$WORK_DIR/assets/external_bg" VLM_WAM_STEP_LIMIT_SCALE=1.0
export VLM_WAM_DESCRIPTION_ROOT="$package/vlm_wam_50task_kit/evaluation/official_language"
export PYTHONPATH="$package/server_scripts/interface_v1:$package/vlm_wam_50task_kit:$package/server_scripts${PYTHONPATH:+:$PYTHONPATH}"
unset VLM_WAM_FIXED_PANEL_DIR VLM_WAM_FEATURE_CACHE_DIR
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export NUM_GPUS=8 NCCL_NVLS_ENABLE=0
py="$VLM_WAM_FASTWAM_PYTHON"
entry="$package/server_scripts/interface_v1/launch.py"
mode=run
for opt in "$@"; do
    case "$opt" in
        --status|--help|-h) exec "$py" -B "$entry" "$@" ;;
        --preflight|--report) mode=cpu ;;
        --smoke-only|--na-only) ;;
        *) echo "Unknown option $opt" >&2; exit 2 ;;
    esac
done
mkdir -p "$out"
exec 9>>"$out/.run.lock"
flock -n 9 || { echo "Another job is active for $id" >&2; exit 75; }
exec > >(tee -a "$out/run.log") 2>&1
date -Is
if [[ "$mode" == cpu ]]; then
    export CUDA_VISIBLE_DEVICES=''
else
    # Keep the container and shared installation read-only. A minimal Ubuntu image
    # may lack system GL libraries. Extract the user's offline bundle privately.
    if ! "$py" -B -c 'import cv2, ctypes; ctypes.CDLL("libvulkan.so.1"); ctypes.CDLL("libEGL.so.1"); ctypes.CDLL("libGL.so.1")' 2>/dev/null; then
        archives="$SHARE_ROOT/users/sj/fastwam/system_deps/ubuntu-22.04-amd64/bundle/archives"
        [[ -d "$archives" ]] || { echo "GPU runtime libraries unavailable. Missing $archives" >&2; exit 2; }
        mkdir -p "$out/tmp"
        overlay="$(mktemp -d "$out/tmp/gpu-libs.XXXXXXXX")"
        echo "[interface] Extracting offline GPU runtime libraries into $overlay"
        for deb in "$archives"/lib*.deb; do
            case "${deb##*/}" in
                libc6*|libstdc++*|libgcc*|libnvidia*|*-dev_*) continue ;;
            esac
            dpkg-deb --extract "$deb" "$overlay"
        done
        export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}$overlay/usr/lib/x86_64-linux-gnu:$overlay/lib/x86_64-linux-gnu"
        "$py" -B -c 'import cv2, ctypes; ctypes.CDLL("libvulkan.so.1"); ctypes.CDLL("libEGL.so.1"); ctypes.CDLL("libGL.so.1")'
    fi
fi
if [[ -n "${ROBOTWIN_OIDN_DIR:-}" ]]; then
    export LD_LIBRARY_PATH="$ROBOTWIN_OIDN_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export LD_PRELOAD="$ROBOTWIN_OIDN_DIR/libOpenImageDenoise_core.so.2.5.1:$ROBOTWIN_OIDN_DIR/libOpenImageDenoise.so.2.5.1${LD_PRELOAD:+:$LD_PRELOAD}"
fi
exec "$py" -B "$entry" "$@"
