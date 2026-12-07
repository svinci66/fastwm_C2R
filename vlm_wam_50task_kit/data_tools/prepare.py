"""Discover Clean archives or replay their recorded controls into portable frame bundles."""
import argparse
from collections import Counter

from kit_config import load_config
from .manifest import file_lock, reindex, write_json, write_lines
from .protocol import index_task, task_names


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("index", "replay"))
    parser.add_argument("--config", help="Site YAML, also configurable with VLM_WAM_CONFIG")
    parser.add_argument("--tasks", nargs="+", help="Defaults to every available Clean task")
    parser.add_argument("--require-all", action="store_true", help="Require all 50 official task names")
    args = parser.parse_args()
    cfg = load_config(args.config)
    paths = cfg["paths"]
    root, sim = paths["clean_data_root"], paths["robotwin_root"]
    tasks = task_names(root, sim, args.tasks, args.require_all)
    output = paths["output_dir"] / "clean_index"
    counts = {}
    for task in tasks:
        rows = index_task(root, sim, task)
        counts[task] = dict(episodes=len(rows), seen=sum(r["seen_count"] for r in rows),
                            accepted_distinct_within_episode=sum(len(r["clean_seen"]) for r in rows),
                            min_eligible_per_episode=min(len(r["clean_seen"]) for r in rows),
                            **Counter(r["split"] for r in rows))
        write_lines(output / f"{task}.jsonl", rows)
        print(task, counts[task], flush=True)
        if args.mode == "replay":
            from .replay import prepare_task
            with file_lock(paths["prepared_dir"] / ".locks" / task):
                prepare_task(root, sim, paths["prepared_dir"], rows, cfg["data"]["object_whitelists"].get(task),
                             paths["output_dir"] / "clean_replay")
            reindex(paths["prepared_dir"])
    write_json(output / "summary.json", counts)


if __name__ == "__main__":
    main()
