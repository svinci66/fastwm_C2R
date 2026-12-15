"""Four-way fixed seed split with a separate CPU summary stage."""
import argparse
from pathlib import Path

from kit_config import load_config
from . import digest, prepare, read, require


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "worker", "summary"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, choices=(1, 2), default=1)
    parser.add_argument("--shard", type=int, choices=range(4))
    args = parser.parse_args()
    out = args.out.resolve()
    if args.stage == "prepare":
        import torch
        require(torch.cuda.device_count() == 4, "Expected exactly four visible GPUs")
        print("GPU:", [torch.cuda.get_device_name(i) for i in range(4)], flush=True)
        prepare(load_config(), out)
        return 0
    plan = read(out / "plan.json")
    plan_id = digest(out / "plan.json")
    if args.stage == "summary":
        from .report import summarize
        return summarize(out, plan, plan_id, args.repeats)
    require(args.shard is not None, "Worker needs --shard")
    from .rollout import worker
    worker(load_config(), out, plan, plan_id, args.shard, args.repeats)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
