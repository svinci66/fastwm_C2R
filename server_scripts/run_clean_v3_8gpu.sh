#!/usr/bin/env bash
# One V3 policy rollout per Clean seed. Never schedule the native visual path.
set -euo pipefail
exec bash "$(dirname "${BASH_SOURCE[0]}")/run_clean_pair_8gpu.sh" --v3-only "$@"
