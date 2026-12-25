#!/usr/bin/env bash
# One isolated job on the same shared workspace as the original V3 A.
set -euo pipefail
if (( $# > 1 )) || [[ $# == 1 && "$1" != --preflight ]]; then
    echo "Usage: bash server_scripts/run_noext_8gpu.sh [--preflight]" >&2
    exit 2
fi
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
export WORK_DIR="$(dirname "$repo")"
[[ "$repo" == "$WORK_DIR/repo" ]] || { echo "Use the server checkout under vlm_wam_50task/repo" >&2; exit 2; }
S="$WORK_DIR/runs/v3_noext_20261225_8gpu"
mkdir -p "$S"
exec 9>>"$S/.run.lock"
flock -n 9 || { echo "Another NoExt command is active" >&2; exit 75; }
cd "$repo"
exec > >(tee -a "$S/run.log") 2>&1
date -Is
python3 -B server_scripts/noext/prepare.py "$S"
exec bash "$S/run.sh" "$@"
