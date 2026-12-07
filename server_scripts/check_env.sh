#!/usr/bin/env bash
# Read-only probe of user environments, FastWAM/RoboTwin checkouts, and shared caches.
set -euo pipefail

if [[ -z "${SHARE_ROOT:-}" ]]; then
  for d in /data/share/*; do
    if [[ -d "$d/users/sj" ]]; then
      SHARE_ROOT="$d"
      break
    fi
  done
fi

echo "SHARE_ROOT=${SHARE_ROOT:-UNSET}"
echo "=== 1. users/sj/fastwam code & envs ==="
if [[ -n "${SHARE_ROOT:-}" && -d "$SHARE_ROOT/users/sj/fastwam" ]]; then
  F="$SHARE_ROOT/users/sj/fastwam"
  ls -la "$F/conda_envs" "$F/envs" "$F/checkpoints" 2>/dev/null || true
  for repo in "$F/FastWAM-main" "$F/FastWAM-git" "$F/RoboTwin-upstream"; do
    if [[ -d "$repo" ]]; then
      echo "--- $repo ---"
      git -C "$repo" rev-parse --short HEAD 2>/dev/null || echo "(not git)"
      ls "$repo" | head -n 12
    fi
  done
  echo "--- activate scripts ---"
  head -n 40 "$F/activate_fastwam_shared.sh" "$F/activate_curobo_shared.sh" 2>/dev/null || true
fi

echo "=== 2. shared conda envs ==="
if [[ -n "${SHARE_ROOT:-}" ]]; then
  ls -la "$SHARE_ROOT/miniconda3/envs" "$SHARE_ROOT/users/sj/conda_env" 2>/dev/null || true
fi
