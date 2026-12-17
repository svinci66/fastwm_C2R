"""Pin the V3 Random panel, check the final V4 EMA and compare paired outcomes."""
import argparse
import json
import math
import os
from pathlib import Path

import torch
import yaml

from evaluation.run import PROTOCOL, load_language, result_folder, task_list, write_json
from kit_config import load_config
from policy.inference import file_sha256, load_head
from policy.v4 import V3_SHA256

FINAL = "checkpoints/step_015525.pt"


def read(path):
    return json.loads(path.read_text())


def verify(out):
    path = out / FINAL
    payload = torch.load(path, map_location="cpu", weights_only=True)
    cfg = payload["config"]
    if (payload["step"] != 15525 or cfg["steps"] != 15525 or cfg["v4_parent_sha256"] != V3_SHA256
            or cfg["exposures_per_task"] != 21600 or not cfg.get("ema_decay") or "raw_model" not in payload):
        raise ValueError(f"Expected completed V4 EMA at {path}")
    head = load_head("MT-M1+", "cpu", path)
    if not all(torch.isfinite(p).all() for p in head.parameters()):
        raise ValueError("Non-finite final EMA")
    print(f"[V4] Verified step 15525 EMA, SHA256={file_sha256(path)}")


def episode_record(folder, sha, task, row, limit):
    path = folder / f"MT-M1+_{sha[:16]}" / f"{row['seed']}.json"
    result = read(path)
    expected = dict(task=task, domain="random", protocol=PROTOCOL, mode="MT-M1+", head_sha256=sha,
                    seed=row["seed"], instruction=row["instruction"], step_limit=limit)
    if (any(result.get(k) != v for k, v in expected.items()) or type(result.get("success")) is not bool
            or not 0 < result["controls"] <= limit or (not result["success"] and result["controls"] != limit)):
        raise ValueError(f"Wrong panel, step limit or result metadata: {path}")
    return result


def episode(folder, sha, task, row, limit):
    return episode_record(folder, sha, task, row, limit)["success"]


def paired(outcomes, version="v4"):
    kept = outcomes.count((True, True))
    lost = outcomes.count((True, False))
    gained = outcomes.count((False, True))
    n = lost + gained
    p = min(1., 2 * sum(math.comb(n, i) for i in range(min(lost, gained) + 1)) / 2**n)
    return dict(episodes=len(outcomes), v3_success=kept + lost, **{version + "_success": kept + gained},
                retained=kept, gained=gained, lost=lost, both_fail=len(outcomes) - kept - n,
                net=gained - lost, retention=kept / (kept + lost) if kept + lost else None,
                mcnemar_exact_two_sided=p)


def audit(cfg, out, compare, *, version="v4", checkpoint=None, reference_dir=None):
    """Validate fixed panels separately from training, then compare one selected EMA."""
    if version not in ("v4", "v5"):
        raise ValueError(version)
    tag = version.upper()
    paths = cfg["paths"]
    root = paths["robotwin_root"]
    description = paths["description_root"] or root / "description"
    tasks = task_list(root, description, ["all"])
    limits = yaml.safe_load((root / "task_config/_eval_step_limit.yml").read_text())
    _, language = load_language(description)
    if len(tasks) != 50:
        raise ValueError(f"Expected 50 evaluation tasks, found {len(tasks)}")
    sha = file_sha256(checkpoint or out / FINAL) if compare else None
    total, per_task, reference_wins = [], {}, 0
    for task in tasks:
        folder = result_folder(cfg, task, "random", 100000, language["files_sha256"])
        snapshot = out / "random_panel" / f"{task}.json"
        if reference_dir is not None:
            panel = read(reference_dir / f"{task}.json")
            if (snapshot.exists() or compare) and panel != read(snapshot):
                raise ValueError(f"Different archived panel for {task}")
        elif snapshot.exists() or compare:
            panel = read(snapshot)
        else:
            original = read(folder / "panel.json")
            panel = {k: original[k] for k in ("task", "domain", "language", "start_seed")}
            panel.update(accepted=original["accepted"][:20], step_limit=int(limits[task]))
        rows = panel["accepted"]
        if (panel["task"] != task or panel["domain"] != "random" or panel["start_seed"] != 100000
                or panel["language"] != language or panel["step_limit"] != int(limits[task])
                or len(rows) != 20 or len({r["seed"] for r in rows}) != 20):
            raise ValueError(f"Invalid V3 reference panel for {task}")
        pairs, gained, lost = [], [], []
        for row in rows:
            before = episode(folder, V3_SHA256, task, row, panel["step_limit"])
            reference_wins += int(before)
            if compare:
                after = episode(folder, sha, task, row, panel["step_limit"])
                pairs.append((before, after))
                if before != after:
                    (gained if after else lost).append(row["seed"])
        if compare:
            per_task[task] = dict(**paired(pairs, version), gained_seeds=gained, lost_seeds=lost)
            total.extend(pairs)
        elif not snapshot.exists():
            write_json(snapshot, panel)
    if version == "v5" and reference_wins != 440:
        raise ValueError(f"V3 reference changed: {reference_wins}/1000")
    if not compare:
        print(f"[{tag}] Verified V3 Random reference {reference_wins}/1000, 50 fixed panels, full step limits")
        return
    stats = paired(total, version)
    improved = sum(t["net"] > 0 for t in per_task.values())
    declined = sum(t["net"] < 0 for t in per_task.values())
    stats.update(tasks_improved=improved, tasks_declined=declined, tasks_tied=50-improved-declined,
                 v3_rate=stats["v3_success"]/1000, **{version + "_rate": stats[version + "_success"]/1000},
                 delta_percentage_points=stats["net"]/10)
    report = dict(protocol=PROTOCOL, domain="random", step_limit_scale=1.0, v3_sha256=V3_SHA256,
                  **{version + "_sha256": sha}, overall=stats, tasks=per_task)
    destination = out / f"v3_vs_{version}.json"
    write_json(destination, report)
    print(f"===== V3 vs {tag} Random, 50 x 20, full limits =====")
    print(json.dumps(stats, indent=2))
    for task, t in per_task.items():
        print(f"{task:28} {t['v3_success']:2} -> {t[version + '_success']:2}  gained={t['gained']} lost={t['lost']}")
    print(f"[{tag}] Complete: {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "verify", "compare"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("VLM_WAM_STEP_LIMIT_SCALE") != "1.0":
        parser.error("V4 requires VLM_WAM_STEP_LIMIT_SCALE=1.0")
    if args.stage == "verify":
        verify(args.out)
    else:
        audit(load_config(), args.out, args.stage == "compare")
