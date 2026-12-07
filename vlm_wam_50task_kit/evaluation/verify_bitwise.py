"""Offline, single archived Clean RGB observation; no RoboTwin simulator or rollout."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from kit_config import load_config
from policy.inference import FrozenPolicy, HEADS, file_sha256

FIXTURE = Path(__file__).resolve().parent / "fixture"


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    cfg = load_config(args.config)
    case = json.loads((FIXTURE / "reference.json").read_text())
    with np.load(FIXTURE / "clean_rgb.npz", allow_pickle=False) as fixture:
        views = fixture["views"]
    expected_z = np.load(FIXTURE / "original_z_bits.npy", allow_pickle=False)
    if digest(views) != case["rgb_sha256"] or digest(expected_z) != case["z_sha256"]:
        raise RuntimeError("Fixture integrity check failed")
    with FrozenPolicy(cfg, "MT-M1+", [case["instruction"]]) as policy:
        z, actions = policy.query(views, case["state"], case["instruction"])
        qwen_forwards = policy.qwen.metrics["forwards"]
    z_bits = z.contiguous().view(torch.uint16).cpu().numpy()
    same_z = np.array_equal(z_bits, expected_z)
    same_a = digest(actions) == case["actions_sha256"]
    report = dict(case=case["case"], z_shape=list(z.shape), z_dtype=str(z.dtype), z_sha256=digest(z_bits),
                  z_unequal_elements=int(np.count_nonzero(z_bits != expected_z)), z_bitwise=same_z,
                  action_shape=list(actions.shape), action_dtype=str(actions.dtype), action_sha256=digest(actions),
                  historical_action_sha256=case["actions_sha256"], actions_bitwise=same_a, qwen_forwards=qwen_forwards,
                  device=torch.cuda.get_device_name(), torch_version=str(torch.__version__),
                  head_sha256=file_sha256(HEADS / "MT-M1+.pt"))
    print(json.dumps(report, indent=2))
    if not (same_z and same_a and qwen_forwards == 1):
        raise RuntimeError("Export differs from reference")
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
