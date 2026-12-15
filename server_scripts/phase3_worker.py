"""Launch the frozen Phase 3 worker with bounded same-seed retries before policy execution."""
import argparse
from pathlib import Path
import sys
from unittest.mock import patch

KIT = Path(__file__).resolve().parents[1] / "vlm_wam_50task_kit"
sys.path.insert(0, str(KIT))

from evaluation import run
from evaluation.phase3 import digest, prepare, read, require
from kit_config import load_config


def prepare_with_retries(original):
    def reset(env, row, config):
        # The worker imports RoboTwin and installs its paths before calling this hook.
        from envs.utils.create_actor import UnStableError

        for attempt in range(1, 6):
            try:
                return original(env, row, config)
            except UnStableError as exc:
                # The expert attempt has its own cleanup. This is the subsequent policy setup.
                print(f"[RESET] {config['task_name']}/{row['seed']} unstable {attempt}/5: {exc}", flush=True)
                env.close_env(clear_cache=True)
                if attempt == 5:
                    raise
                # Repeat the complete expert reset, preserving its task-specific side effects.
                # No policy action was executed. Do not modify the panel or accept an unstable scene.

    return reset


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--shard", type=int, choices=range(4), required=True)
    p.add_argument("--recover", action="store_true")
    args = p.parse_args()
    out, source = args.out.resolve(), args.source.resolve()
    cfg = load_config()
    require((out / "plan.json").is_file(), "Missing original Phase 3 plan")
    if args.recover:
        # The existing plan must match including weights, source fingerprints and shard assignments.
        prepare(cfg, out, source)
    plan = read(out / "plan.json")
    require(plan["experiment"] == "phase3-single-query-v1" and plan["source"] == str(source)
            and plan["source_id"] == digest(source / "plan.json"), "Wrong or changed Phase 2 plan")
    from evaluation.phase3.rollout import worker

    print(f"[RESET] same-seed retries enabled, wrapper SHA256={digest(Path(__file__))}", flush=True)
    with patch.object(run, "prepare_policy_scene", prepare_with_retries(run.prepare_policy_scene)):
        worker(cfg, out, plan, digest(out / "plan.json"), args.shard)


if __name__ == "__main__":
    main()
