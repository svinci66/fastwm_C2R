#!/usr/bin/env bash
# Single node by default. Multiple nodes share the same output and prepared data.
set -euo pipefail
kit="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
# This bootstrap interpreter only needs PyYAML. torchrun always uses runtime.fastwam_python.
py="$( "${CONFIG_PYTHON:-python3}" - "$kit" "$@" <<'PY'
import argparse
import sys
sys.path.insert(0, sys.argv[1])
from kit_config import load_config
p = argparse.ArgumentParser(add_help=False)
p.add_argument('--config')
args, _ = p.parse_known_args(sys.argv[2:])
print(load_config(args.config)['runtime']['fastwam_python'])
PY
)"
nodes="${NNODES:-1}"
if [[ "$nodes" == 1 ]]; then
  rendezvous=(--standalone)
else
  : "${MASTER_ADDR:?set the address of rank 0}" "${NODE_RANK:?set the rank of this node}"
  rendezvous=(--nnodes "$nodes" --node_rank "$NODE_RANK" --master_addr "$MASTER_ADDR" --master_port "${MASTER_PORT:-29500}")
fi
exec "$py" -m torch.distributed.run "${rendezvous[@]}" --nproc_per_node "${NPROC_PER_NODE:-gpu}" "$kit/train_ddp.py" "$@"
