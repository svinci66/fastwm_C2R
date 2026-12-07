#!/usr/bin/env bash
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

if [[ -z "${WORK_DIR:-}" ]]; then
  if [[ -n "${SHARE_ROOT:-}" ]]; then
    export WORK_DIR="$SHARE_ROOT/users/sj/vlm_wam_50task"
  else
    export WORK_DIR="$PWD/vlm_wam_50task"
  fi
fi

mkdir -p "$WORK_DIR"
PID_FILE="$WORK_DIR/download.pid"
LOG_FILE="$WORK_DIR/download.log"

if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
  echo "Download already running (PID $(cat "$PID_FILE"))."
  echo "Monitor: tail -f $LOG_FILE"
  exit 0
fi

nohup python3 -u "$SCRIPT_DIR/download_robotwin.py" > "$LOG_FILE" 2>&1 &
PID=$!
echo "$PID" > "$PID_FILE"
echo "Started background download (PID $PID)"
echo "WORK_DIR: $WORK_DIR"
echo "LOG_FILE: $LOG_FILE"
sleep 2
echo "--- initial log ---"
tail -n 20 "$LOG_FILE" || true
echo "--- monitor with ---"
echo "tail -f $LOG_FILE"
