"""Independently replay one sealed Clean trajectory into a temporary directory and compare all masks."""
import argparse
import json
from pathlib import Path
import tempfile

import cv2

from kit_config import load_config
from .manifest import load_json, write_json
from .protocol import index_task
from .replay import aligned_episode, clean_config, simulator_directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    parser.add_argument("--task", required=True)
    parser.add_argument("--episode", required=True, type=int)
    args = parser.parse_args()
    cfg = load_config(args.config)
    paths = cfg["paths"]
    sim, raw, prepared = (paths[k] for k in ("robotwin_root", "clean_data_root", "prepared_dir"))
    locked = load_json(prepared / "episodes" / args.task / f"e{args.episode:03}" / "registration.json")
    if not locked["passed"]:
        raise ValueError("Choose a registered episode with accepted label images")
    row = next(r for r in index_task(raw, sim, args.task) if r["episode"] == args.episode)
    row["frame_indices"] = [r["frame"] for r in locked["frames"]]
    row["instructions"] = [r["instruction"] for r in locked["frames"]]
    cv2.setNumThreads(1)
    with tempfile.TemporaryDirectory() as tmp, simulator_directory(sim):
        from eval_policy import class_decorator
        env = class_decorator(args.task)
        try:
            result = aligned_episode(raw, Path(tmp), row, env, clean_config(sim, args.task, tmp),
                                     cfg["data"]["object_whitelists"].get(args.task))
        finally:
            if "_take_picture" in vars(env):
                del env._take_picture
            env.close_env(clear_cache=True)
    digests = [r["labels_sha256"] for r in result["frames"]]
    originals = [r["labels_sha256"] for r in locked["frames"]]
    summary = dict(task=args.task, episode=args.episode, passed=result["passed"], reasons=result["reasons"],
                   compared=len(digests), expected=len(originals), masks_bitwise_equal=digests == originals,
                   observed=result["registration_observed"])
    write_json(paths["output_dir"] / "replay_check" / f"{args.task}_e{args.episode:03}.json", summary)
    print(json.dumps(summary, indent=2))
    if not (result["passed"] and digests == originals):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
