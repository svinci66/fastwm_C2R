"""Validate the archived panel and select only the final EMA of an integrated V5 run."""
import argparse
import os
from pathlib import Path
import sys

from evaluation.v4 import audit
from kit_config import load_config
from policy.inference import file_sha256
from training.v5_run import verify_final


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "verify", "compare"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("VLM_WAM_STEP_LIMIT_SCALE") != "1.0":
        parser.error("V5 requires VLM_WAM_STEP_LIMIT_SCALE=1.0")
    panel = args.out.parent / "mt_m1_50t_v4" / "random_panel"
    checkpoint = None if args.stage == "prepare" else verify_final(args.out)
    if args.stage == "verify":
        print(f"[V5] Verified EMA {checkpoint}, SHA256={file_sha256(checkpoint)}", file=sys.stderr)
        print(checkpoint)
    else:
        audit(load_config(), args.out, args.stage == "compare", version="v5",
              checkpoint=checkpoint, reference_dir=panel)
