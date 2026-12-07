#!/usr/bin/env bash
# Safely switch single-stream ckpt download to 8-chunk parallel downloader (reuses downloaded bytes).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -z "${SHARE_ROOT:-}" ]]; then
  for d in /data/share/*; do
    if [[ -d "$d/users/sj" ]]; then
      export SHARE_ROOT="$d"
      break
    fi
  done
fi
export WORK_DIR="${WORK_DIR:-$SHARE_ROOT/users/sj/vlm_wam_50task}"

# Stop old single-stream download_robotwin.py (and its child curl) if running
if [[ -f "$WORK_DIR/download.pid" ]]; then
  OLD_PID="$(cat "$WORK_DIR/download.pid")"
  if kill -0 "$OLD_PID" 2>/dev/null; then
    echo "Stopping single-stream download PID $OLD_PID ..."
    pkill -P "$OLD_PID" 2>/dev/null || true
    kill "$OLD_PID" 2>/dev/null || true
    sleep 2
  fi
fi

LOG_FILE="$WORK_DIR/fast_ckpt.log"
PID_FILE="$WORK_DIR/fast_ckpt.pid"
if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
  echo "Fast ckpt downloader already running (PID $(cat "$PID_FILE"))."
  tail -n 15 "$LOG_FILE" || true
  exit 0
fi
nohup python3 -u "$SCRIPT_DIR/fast_download_ckpt.py" > "$LOG_FILE" 2>&1 &
PID=$!
echo "$PID" > "$PID_FILE"
echo "Started 8-chunk parallel ckpt downloader (PID $PID)"
sleep 3
tail -n 15 "$LOG_FILE" || true
