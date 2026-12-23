#!/usr/bin/env bash
# Stage the same isolated Geo1 recipe for a CPU check or the four-GPU job.
set -euo pipefail
if (( $# > 1 )) || [[ -n "${1:-}" && "$1" != --preflight ]]; then
    echo "Usage: bash server_scripts/run_geo1_4gpu.sh [--preflight]" >&2
    exit 2
fi
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
work="$(dirname "$repo")"
src="$repo/server_scripts/geo1"
dest="$work/runs/v3_geometry_20261223"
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
    files=(geometry.py verify.py panel.py prepare.py run.sh files.sha256)
    # Only the d841099 CPU preflight may be upgraded in place. Its verifier
    # checksum is part of the decoder provenance once fitting has started.
    declare -A previous=(
        [verify.py]=2c22bdd59cf84b58b4b570331c29cee7d460737ccbdcbb2d690c1b0a4757b7fe
        [files.sha256]=78950cbacf582f15d31f4f2fdec84a855afc542eb49170573561ec3e3faabe2b
    )
    pending=()
    for file in "${files[@]}"; do
        if [[ ! -e "$dest/$file" ]]; then
            pending+=("$file")
        elif ! cmp -s "$src/$file" "$dest/$file"; then
            if [[ -z "${previous[$file]:-}" ]] || ! echo "${previous[$file]}  $dest/$file" | sha256sum --check --status; then
                echo "Existing $dest/$file differs. Preserving the previous run." >&2
                exit 1
            fi
            if [[ -e "$dest/decoder.pt" || -e "$dest/decoder.json" || -d "$dest/training" ]]; then
                echo "Keeping the fitted decoder and original scripts. Resume with bash $dest/run.sh" >&2
                exit 1
            fi
            pending+=("$file")
        fi
    done
    for file in "${pending[@]}"; do
        cp "$src/$file" "$dest/.$file.staging"
        mv "$dest/.$file.staging" "$dest/$file"
    done
) 8>>"$dest/.staging.lock"
exec bash "$dest/run.sh" "$@"
