"""Independently read both smoke checkpoints and rank telemetry, and enumerate the 50-task schedule."""
import argparse
from collections import Counter
import json
from pathlib import Path

import torch

from kit_config import load_config
from policy.heads import MultiTaskHead
from train_ddp import state_digest
from training.features import file_digest
from training.stream import BalancedBatches


def schedule_check(batch):
    # Exercise uneven task pool sizes, including registration exclusions.
    pools = [[(task, row) for row in range(528 if task % 5 == 0 else 540)] for task in range(50)]
    steps = (50 * 5760) // batch
    planner = BalancedBatches(pools, batch, 0, 1, 17, 0, steps)
    counts = Counter()
    for items in planner:
        if sum(variant == 0 for _, variant in items) != batch // 4:
            raise ValueError("Global mini-batch ratio mismatch")
        counts.update((task, variant == 0) for (task, _), variant in items)
    if any(counts[t, True] != 1440 or counts[t, False] != 4320 for t in range(50)):
        raise ValueError("50-task exposure mismatch")
    # Confirm 8 disjoint rank slices recover full global batches after a restart.
    reference = list(BalancedBatches(pools, batch, 0, 1, 17, 71, 73))
    shards = [iter(BalancedBatches(pools, batch, rank, 8, 17, 71, 73)) for rank in range(8)]
    if reference != [sum((next(s) for s in shards), []) for _ in range(2)]:
        raise ValueError("Reconstructed global batches differ")
    return dict(batch=batch, steps=steps, tasks=50, exposures=steps * batch, identity_per_task=1440,
                augmented_per_task=4320, eight_rank_partition_checked_at_steps=[72, 73])


def verify(run):
    sessions = []
    for begin, end in ((0, 5), (5, 10)):
        session = json.loads((run / f"session_{begin:06}_{end:06}.json").read_text())
        rank, = session["ranks"]
        path = run / "checkpoints" / f"step_{end:06}.pt"
        state = torch.load(path, weights_only=True, map_location="cpu")
        head = MultiTaskHead("M1+")
        head.load_state_dict(state["model"], strict=True)
        if state["step"] != end or state_digest(head) != rank["head_sha256_after"]:
            raise ValueError(f"Step {end} head digest mismatch")
        optimizer_states = state["optimizer"]["state"]
        if len(optimizer_states) != len(list(head.parameters())) or any(
                int(s["step"]) != end or not torch.isfinite(s["exp_avg"]).all() for s in optimizer_states.values()):
            raise ValueError(f"Step {end} optimizer state is incomplete")
        if (session["global_batch"], session["identity"], session["augmented"], session["world_size"],
            rank["qwen"]["forwards"], rank["vae_clean_forwards"], rank["vae_aug_forwards"],
            rank["head_trainable_parameters"]) != (4, 5, 15, 1, 20, 20, 0, 1900096):
            raise ValueError("Smoke run has an unexpected exposure or architecture contract")
        if (session["feature_cache_enabled"] or rank["qwen"]["grad_tensors"] or rank["vae_grad_tensors"] or
            rank["qwen"]["trainable_parameters"] or rank["head_sha256_before"] == rank["head_sha256_after"]):
            raise ValueError("Frozen-forward or optimizer ownership check failed")
        if not (session["start_step"] == begin and session["end_step"] == end and
                session["resumed"] == bool(begin) and session["optimizer_restored_at_step"] == (begin or None)):
            raise ValueError("Incorrect resume state")
        session["checkpoint"] = path.relative_to(run).as_posix()
        session["checkpoint_sha256"] = file_digest(path)
        sessions.append(session)
    if sessions[0]["ranks"][0]["head_sha256_after"] != sessions[1]["ranks"][0]["head_sha256_before"]:
        raise ValueError("Relaunched trainer did not restore the step-five model exactly")
    torch.manual_seed(17)
    seeded = state_digest(MultiTaskHead("M1+"))
    if sessions[0]["ranks"][0]["head_sha256_before"] != seeded:
        raise ValueError("Smoke run did not start from the shipped seed-17 head")
    return dict(passed=True, steps=10, torchrun_nproc_per_node=1, global_batch=4,
                initialized_head_sha256=seeded,
                online_qwen_forwards=40, clean_vae_forwards=40, augmented_vae_forwards=0,
                exposures=40, identity=10, augmented=30, checkpoint_continuity_exact=True,
                verified_optimizer_steps=[5, 10], sessions=sessions,
                schedule_checks=[schedule_check(batch) for batch in (32, 64)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    parser.add_argument("--run_name", default="ddp_smoke_10")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    root = load_config(args.config)["paths"]["output_dir"] / "training" / args.run_name
    content = json.dumps(verify(root), indent=2, sort_keys=True) + "\n"
    if args.report:
        args.report.write_text(content)
    else:
        print(content, end="")
