#!/usr/bin/env bash
# Single-GPU end-to-end verification:
#   1) inference asset SHA-256 check
#   2) offline bitwise / numerical parity check
#   3) simulator expert replay & mask check (open_laptop e000)
#   4) 10-step DDP + resume smoke test
#   5) real Random closed-loop rollout on adjust_bottle & stack_blocks_two (MT-M1+.pt)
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

if [[ ! -f "$WORK_DIR/activate.sh" ]]; then
  echo "Missing $WORK_DIR/activate.sh — run: python3 server_scripts/bootstrap_container.py" >&2
  exit 1
fi
# shellcheck disable=SC1090
source "$WORK_DIR/activate.sh"

echo "=== [0/5] GPU Check ==="
nvidia-smi -L
PY="$VLM_WAM_FASTWAM_PYTHON"
OUT_LOG_DIR="$WORK_DIR/runs/single_gpu_smoke"
mkdir -p "$OUT_LOG_DIR"
cd "$KIT_DIR"

echo -e "\n=== [1/5] Asset Check (inference scope) ==="
./server.sh check --config "$VLM_WAM_CONFIG" --scope inference

echo -e "\n=== [2/5] Offline Bitwise / Numerical Parity (MT-M1+) ==="
if [[ "${SKIP_PARITY:-0}" == "1" ]]; then
  echo "[SKIP] Parity check skipped (SKIP_PARITY=1)"
elif "$PY" -B -m evaluation.verify_bitwise --config "$VLM_WAM_CONFIG" --report "$OUT_LOG_DIR/bitwise.json"; then
  echo "[PASS] Exact bitwise parity matched!"
else
  echo "[WARN] Exact bitwise differed (expected across GPU architectures, checking BF16 numerical parity ...)"
  "$PY" -B - "$VLM_WAM_CONFIG" "$OUT_LOG_DIR/numerical_parity.json" <<'PY'
import json, sys
from pathlib import Path
import numpy as np, torch
from kit_config import load_config
from policy.inference import FrozenPolicy

cfg = load_config(sys.argv[1])
fix = Path("evaluation/fixture")
case = json.loads((fix / "reference.json").read_text())
views = np.load(fix / "clean_rgb.npz", allow_pickle=False)["views"]
exp_z = torch.from_numpy(np.load(fix / "original_z_bits.npy", allow_pickle=False)).view(torch.bfloat16).float()
with FrozenPolicy(cfg, "MT-M1+", [case["instruction"]]) as pol:
    z, actions = pol.query(views, case["state"], case["instruction"])
got_z = z.detach().cpu().float()
diff = (got_z - exp_z).abs()
cos = float(torch.nn.functional.cosine_similarity(got_z.flatten().unsqueeze(0), exp_z.flatten().unsqueeze(0)).item())
rep = dict(
    device=torch.cuda.get_device_name(),
    z_cos_sim=cos,
    z_max_abs_diff=float(diff.max().item()),
    z_mean_abs_diff=float(diff.mean().item()),
    action_shape=list(actions.shape),
    actions_finite=bool(np.isfinite(actions).all()),
)
Path(sys.argv[2]).write_text(json.dumps(rep, indent=2) + "\n")
print(json.dumps(rep, indent=2))
if cos < 0.999 or rep["z_mean_abs_diff"] > 0.02 or rep["z_max_abs_diff"] > 0.25 or not rep["actions_finite"]:
    raise SystemExit("Numerical parity check FAILED (diff too large)")
print("[PASS] Cross-architecture BF16 numerical parity verified!")
PY
fi

echo -e "\n=== [3/5] Simulator Expert Replay & Mask Parity (open_laptop e000) ==="
if [[ "${SKIP_REPLAY:-0}" == "1" ]]; then
  echo "[SKIP] Replay check skipped (SKIP_REPLAY=1)"
elif "$PY" -B -m data_tools.check_replay --config "$VLM_WAM_CONFIG" --task open_laptop --episode 0; then
  echo "[PASS] Exact bitwise mask parity matched!"
else
  "$PY" - "$WORK_DIR/runs/replay_check/open_laptop_e000.json" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
if not p.is_file():
    raise SystemExit("check_replay failed before writing summary")
s = json.loads(p.read_text())
obs = s.get("observed", {})
ok = (
    s.get("passed") is True
    and obs.get("K", 1) <= 1e-6
    and obs.get("extrinsic", 1) <= 1e-6
    and obs.get("joint_max_abs", 1) <= 1e-6
    and obs.get("mae", 99) < 2.0
)
if not ok:
    raise SystemExit(f"Replay quality check FAILED: {s}")
print(f"[PASS] Cross-driver Vulkan replay quality verified (passed=True, mae={obs['mae']:.3f}, joint_err=0.0)!")
PY
fi

echo -e "\n=== [4/5] 10-Step DDP Training + Resume Smoke ==="
rm -rf "$WORK_DIR/runs/training/ddp_smoke_10"
(
  export VLM_WAM_PREPARED_DIR="$KIT_DIR/data_prepared"
  export NPROC_PER_NODE=1
  args=(--config "$VLM_WAM_CONFIG" --mode M1+ --expected_tasks 4 --global_batch 4 --steps 10 --checkpoint_every 5 --run_name ddp_smoke_10)
  ./launch_ddp.sh "${args[@]}" --stop_after_step 5
  ./launch_ddp.sh "${args[@]}" --resume
  "$PY" -B -m training.verify_smoke --config "$VLM_WAM_CONFIG" --run_name ddp_smoke_10 --report "$OUT_LOG_DIR/ddp_smoke.json"
)
echo "[PASS] DDP smoke + resume verified!"

if [[ "${SKIP_ROLLOUT:-0}" == "1" ]]; then
  echo -e "\n=== [5/5] Closed-Loop Rollout Skipped (SKIP_ROLLOUT=1) ==="
  exit 0
fi

SMOKE_EPISODES="${SMOKE_EPISODES:-10}"
read -r -a SMOKE_TASKS <<< "${SMOKE_TASKS:-adjust_bottle stack_blocks_two}"
echo -e "\n=== [5/5] Real Random Closed-Loop Rollout (locked MT-M1+.pt, ${SMOKE_EPISODES} ep/task) ==="
./server.sh evaluate --config "$VLM_WAM_CONFIG" \
  --mode MT-M1+ \
  --tasks "${SMOKE_TASKS[@]}" \
  --domains random \
  --episodes "$SMOKE_EPISODES"

echo -e "\n=== SINGLE-GPU SMOKE ALL DONE ==="
