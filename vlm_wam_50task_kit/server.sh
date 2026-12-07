#!/usr/bin/env bash
# Server stages use the same site configuration as launch_ddp.sh.
set -euo pipefail
stage="${1:-help}"
case "$stage" in
  fit|prepare|evaluate|index|check) shift ;;
  *) echo "Usage: ./server.sh {index|prepare|fit|evaluate|check} [stage options]"; exit 2 ;;
esac
kit="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$kit"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
site_args=()
args=()
while (($#)); do
  case "$1" in
    --config) site_args=(--config "${2:?Expected a configuration file}"); shift 2 ;;
    --config=*) site_args=(--config "${1#--config=}"); shift ;;
    *) args+=("$1"); shift ;;
  esac
done
py="$("${CONFIG_PYTHON:-python3}" - "${site_args[@]}" <<'PY'
import argparse
from kit_config import load_config
p = argparse.ArgumentParser()
p.add_argument("--config")
print(load_config(p.parse_args().config)["runtime"]["fastwam_python"])
PY
)"
if [[ "$stage" == evaluate || "$stage" == prepare || "$stage" == fit ]]; then
  if [[ -n "${ROBOTWIN_OIDN_DIR:-}" ]]; then
    oidn="$ROBOTWIN_OIDN_DIR"
    export LD_LIBRARY_PATH="$oidn${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export LD_PRELOAD="$oidn/libOpenImageDenoise_core.so.2.5.1:$oidn/libOpenImageDenoise.so.2.5.1${LD_PRELOAD:+:$LD_PRELOAD}"
  fi
fi
case "$stage" in
  index) exec "$py" -m data_tools.prepare index "${site_args[@]}" "${args[@]}" ;;
  check) exec "$py" -m tools.check_assets "${site_args[@]}" "${args[@]}" ;;
  evaluate) exec "$py" -m evaluation.run "${site_args[@]}" "${args[@]}" ;;
  prepare) exec "$py" -m data_tools.prepare replay --require-all "${site_args[@]}" "${args[@]}" ;;
  fit)
    "$py" -m data_tools.prepare replay --require-all "${site_args[@]}"
    exec ./launch_ddp.sh "${site_args[@]}" "${args[@]}"
    ;;
esac
