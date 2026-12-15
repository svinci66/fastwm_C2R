"""Four-worker Phase 3 driver. The summary stage needs no GPU."""

import argparse
from pathlib import Path

from kit_config import load_config
from . import digest, prepare, read, require


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("prepare", "worker", "summary"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--shard", type=int, choices=range(4))
    args = p.parse_args()
    out, source = args.out.resolve(), args.source.resolve()
    if args.stage == "prepare":
        import torch

        require(torch.cuda.device_count() == 4, "Expected 4 visible CUDA devices")
        prepare(load_config(), out, source)
        return 0
    plan = read(out / "plan.json")
    plan_id = digest(out / "plan.json")
    require(
        plan["experiment"] == "phase3-single-query-v1"
        and plan["source"] == str(source)
        and plan["source_id"] == digest(source / "plan.json"),
        "Wrong or changed Phase 2 plan",
    )
    if args.stage == "summary":
        from .report import summarize

        return summarize(out, plan, plan_id)
    require(args.shard is not None, "Missing shard")
    from .rollout import worker

    worker(load_config(), out, plan, plan_id, args.shard)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
