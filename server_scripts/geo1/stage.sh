#!/usr/bin/env bash
# Stage an isolated, immutable Geo1 recipe for a CPU check or a single-node job.
set -euo pipefail
gpus="${1:?Expected 4 or 8 GPUs}"
shift
if (( $# > 1 )) || [[ -n "${1:-}" && "$1" != --preflight ]]; then
    echo "Usage: bash server_scripts/run_geo1_${gpus}gpu.sh [--preflight]" >&2
    exit 2
fi
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
work="$(dirname "$repo")"
src="$repo/server_scripts/geo1"
case "$gpus" in
    4) dest="$work/runs/v3_geometry_20261223" ;;
    8) dest="$work/runs/v3_geometry_20261223_8gpu" ;;
    *) echo "Expected 4 or 8 GPUs" >&2; exit 2 ;;
esac
[[ "$repo" == "$work/repo" ]] || { echo "Run from the server checkout under vlm_wam_50task/repo" >&2; exit 2; }
if ! git -C "$repo" cat-file -e '2602f8b2ca16cc757a4cf537b560e7346160e62f^{commit}'; then
    echo "Missing the V3 base revision. Fetch commit 2602f8b2ca16cc757a4cf537b560e7346160e62f from origin." >&2
    exit 2
fi
(cd "$src" && sha256sum -c files.sha256)
mkdir -p "$dest"
(
    flock -n 8 || { echo "Another Geo1 staging command is active" >&2; exit 75; }
    exec 7>>"$dest/.run.lock"
    flock -n 7 || { echo "Geo1 is active. Staging skipped." >&2; exit 75; }
    # Both legacy four-GPU snapshots pin geometry.py in code/ and in decoder.pt.
    # Verify the old files in place. Only an unfitted d841099 CPU check needs
    # the pre-existing libGL fix, which leaves the source snapshot unchanged.
    if [[ "$gpus" == 4 && -f "$dest/files.sha256" ]]; then
        legacy="$(sha256sum "$dest/files.sha256")"
        case "${legacy%% *}" in
            81968f485e36113f9ab9bb0483a9c75f188e9335160161b21d85b1b120c84468|78950cbacf582f15d31f4f2fdec84a855afc542eb49170573561ec3e3faabe2b)
                (cd "$dest" && sha256sum -c files.sha256)
                if [[ "$legacy" == 78950cba* && ! -e "$dest/decoder.pt" && ! -e "$dest/decoder.json" && ! -d "$dest/training" ]]; then
                    for file in verify.py files.sha256; do
                        git -C "$repo" show "7c8370ca4286339bd8dd8f0f7c247393bfc86089:server_scripts/geo1/$file" > "$dest/.$file.staging"
                        mv "$dest/.$file.staging" "$dest/$file"
                    done
                fi
                echo "[geo1] Keeping the original four-GPU snapshot"
                exit 0
                ;;
        esac
    fi
    files=(geometry.py verify.py panel.py prepare.py check_nccl.py run.sh files.sha256)
    pending=()
    for file in "${files[@]}"; do
        if [[ ! -e "$dest/$file" ]]; then
            pending+=("$file")
        elif ! cmp -s "$src/$file" "$dest/$file"; then
            echo "Existing $dest/$file differs. Preserving the previous run." >&2
            exit 1
        fi
    done
    for file in "${pending[@]}"; do
        cp "$src/$file" "$dest/.$file.staging"
        mv "$dest/.$file.staging" "$dest/$file"
    done
) 8>>"$dest/.staging.lock"
# Also inherited by the frozen four-GPU launcher.
export NCCL_NVLS_ENABLE=0
exec bash "$dest/run.sh" "$@"
