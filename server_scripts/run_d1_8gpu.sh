#!/usr/bin/env bash
# Stage D1 once. Never replace trained weights, edited snapshots or running jobs.
set -euo pipefail
if (( $# > 1 )) || [[ $# == 1 && "$1" != --preflight ]]; then
    echo "Usage: bash server_scripts/run_d1_8gpu.sh [--preflight]" >&2
    exit 2
fi
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
work="$(dirname "$repo")"
src="$repo/server_scripts/d1"
dest="$work/runs/v3_d1_20261224_8gpu"
[[ "$repo" == "$work/repo" ]] || { echo "Run from the server checkout under vlm_wam_50task/repo" >&2; exit 2; }
if ! git -C "$repo" cat-file -e '2602f8b2ca16cc757a4cf537b560e7346160e62f^{commit}'; then
    echo "Missing the V3 base revision. Fetch 2602f8b2ca16cc757a4cf537b560e7346160e62f from origin." >&2
    exit 2
fi
(cd "$src" && sha256sum -c files.sha256)
mkdir -p "$dest"
exec 9>>"$dest/.run.lock"
flock -n 9 || { echo "A D1 command is already active" >&2; exit 75; }
mapfile -t files < <(awk '{print $2}' "$src/files.sha256")
files+=(files.sha256)
for file in "${files[@]}"; do
    if [[ -e "$dest/$file" ]] && ! cmp -s "$src/$file" "$dest/$file"; then
        echo "Existing $dest/$file differs. Preserving the previous run." >&2
        exit 1
    fi
done
for file in "${files[@]}"; do
    if [[ ! -e "$dest/$file" ]]; then
        cp "$src/$file" "$dest/.$file.staging"
        mv "$dest/.$file.staging" "$dest/$file"
    fi
done
# Keep the same lock across staging and execution.
exec bash "$dest/run.sh" "$@"
