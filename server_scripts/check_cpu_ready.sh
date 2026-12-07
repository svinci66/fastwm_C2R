#!/usr/bin/env bash
# CPU-node final readiness check: ckpt + qwen env + inference SHA-256 + 50-task index + DTD/COCO scan.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
KIT_DIR="$(cd "$SCRIPT_DIR/../vlm_wam_50task_kit" && pwd)"

if [[ -z "${SHARE_ROOT:-}" ]]; then
  for d in /data/share/*; do
    if [[ -d "$d/users/sj" ]]; then
      export SHARE_ROOT="$d"
      break
    fi
  done
fi
export WORK_DIR="${WORK_DIR:-$SHARE_ROOT/users/sj/vlm_wam_50task}"

echo "=== 1. Background Jobs Status ==="
for name in fast_ckpt build_qwen; do
  log="$WORK_DIR/${name}.log"
  if [[ -f "$log" ]]; then
    echo "--- tail $name.log ---"
    tail -n 6 "$log"
  fi
done
if [[ -d "$WORK_DIR/assets/_hf_raw/ckpt_parts" ]]; then
  echo "--- ckpt_parts size ---"
  du -sh "$WORK_DIR/assets/_hf_raw/ckpt_parts" 2>/dev/null || true
fi

echo -e "\n=== 2. Refresh site.yaml & Check Inference Assets ==="
python3 "$SCRIPT_DIR/setup_site.py"
# shellcheck disable=SC1090
source "$WORK_DIR/activate.sh"

cd "$KIT_DIR"
./server.sh check --config "$VLM_WAM_CONFIG" --scope inference || echo "[PENDING] Waiting for step_136320.pt to finish."

echo -e "\n=== 3. Check Natural Texture Datasets (DTD / COCO) on Shared Drive ==="
find "$SHARE_ROOT/datasets" -maxdepth 3 \( -iname "*dtd*" -o -iname "*coco*" -o -iname "*texture*" \) 2>/dev/null | sort | head -n 20 || true
