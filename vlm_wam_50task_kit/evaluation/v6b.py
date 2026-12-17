"""Verify the V6-B EMA, schedule a fixed Random prefix and compare both models at the same horizon."""
import argparse
import json
import os
from pathlib import Path

import torch
import yaml

from evaluation.run import PROTOCOL, load_language, result_folder, scaled_limit, task_list, write_json
from evaluation.v4 import episode_record, paired, read
from kit_config import load_config
from policy.inference import file_sha256, load_head
from policy.v4 import V3_SHA256
from policy.v6b import STATS_SHA256, V6B_CONFIG, check_training_inputs
from training.features import digest_object

FINAL = "checkpoints/step_010350.pt"
PANEL_SHA256 = "4e55c9e918223e1a546f1d509c14702c77185eacfc4a7b9946f00d781527b60f"
FASTWAM_SHA256 = "f2377831e5a39a715543df0e3bfd73b748e8264c4cb78b3e787659f14f77e1bc"


def verify(out):
    from train_ddp import state_digest
    path = out / FINAL
    state = torch.load(path, weights_only=True, map_location="cpu")
    config = state["config"]
    check_training_inputs(config)
    expected = dict(**V6B_CONFIG, steps=10350, expected_tasks=46, exposures_per_task=14400, global_batch=64,
                    seed=17, aug_profile="v3", gate_loss_weight=0.05, ema_decay=0.999,
                    lr=0.0003, final_lr=0.000015, dual_shallow=True, spatial_gate=True)
    if (state["step"] != 10350 or any(config.get(k) != v for k, v in expected.items())
            or len(set(config["tasks"])) != 46 or config.get("stream_offset", 0) != 0
            or any(k.endswith("_parent_sha256") for k in config)):
        raise ValueError("Unexpected V6-B final checkpoint or training recipe")
    head = load_head("MT-M1+", "cpu", path)
    opt = state["optimizer"]["state"]
    if (len(opt) != len(list(head.parameters())) or any(int(v["step"]) != 10350 for v in opt.values())
            or not all(torch.isfinite(v).all() for k in ("model", "raw_model") for v in state[k].values())):
        raise ValueError("Invalid V6-B optimizer step, raw weights or EMA")
    ema = state_digest(head)
    head.load_state_dict(state["raw_model"], strict=True)
    raw = state_digest(head)
    sessions = list(out.glob("session_*_010350.json"))
    if not sessions:
        print("[WARN] Final session file missing. Only checkpoint checks were possible.")
    for session in sessions:
        rows = read(session)["ranks"]
        if len(rows) != 4 or any(r["ema_sha256_after"] != ema or r["head_sha256_after"] != raw for r in rows):
            raise ValueError(f"V6-B checkpoint differs from DDP ranks in {session}")
    print(f"[V6-B] Verified step 10350 EMA, SHA256={file_sha256(path)}")


def schedule(slots, count):
    # V4/V5 mean seconds between consecutive results within each task, plus one
    # model start per task. These estimates affect worker placement only.
    seconds = read(Path(__file__).with_name("random_task_seconds.json"))
    if not 1 <= slots <= len(seconds) or count < 1:
        raise ValueError("Invalid number of workers or episodes")
    groups = [[] for _ in range(slots)]
    loads = [0] * slots
    for task in sorted(seconds, key=seconds.get, reverse=True):
        i = loads.index(min(loads))
        groups[i].append(task)
        loads[i] += 256 + seconds[task] * count
    return groups


def outcome(folder, sha, task, row, limit, horizon):
    result = episode_record(folder, sha, task, row, limit)
    if result["chunks"] != (result["controls"] + 23) // 24:
        raise ValueError(f"Wrong action chunk count: {task} seed={row['seed']}")
    return result["success"] and result["controls"] <= horizon


def audit(cfg, out, scale, count, compare):
    paths = cfg["paths"]
    root = paths["robotwin_root"]
    description = paths["description_root"] or root / "description"
    tasks = task_list(root, description, ["all"])
    limits = yaml.safe_load((root / "task_config/_eval_step_limit.yml").read_text())
    _, language = load_language(description)
    archived = out.parent / "mt_m1_50t_v4" / "random_panel"
    panels = {t: read(archived / f"{t}.json") for t in tasks}
    if len(tasks) != 50 or digest_object(panels) != PANEL_SHA256:
        raise ValueError("Unexpected archived 50 x 20 V3 panel")
    suffix = "_65" if scale == 0.65 else ""
    candidate = cfg
    if suffix:
        candidate = dict(cfg, paths=dict(paths, output_dir=out / "short65"))
    sha = file_sha256(out / FINAL) if compare else None
    before_wins, pairs, per_task = 0, [], {}
    for task, panel in panels.items():
        path = out / ("random_panel" + suffix) / f"{task}.json"
        fixed = dict(panel, v6b_scale=scale)
        if panel["language"] != language or panel["step_limit"] != int(limits[task]):
            raise ValueError(f"Language or step limit changed for {task}")
        if path.exists() or compare:
            if fixed != read(path):
                raise ValueError(f"Fixed panel was changed: {path}")
        else:
            write_json(path, fixed)
        src, dest = [result_folder(c, task, "random", 100000, language["files_sha256"]) for c in (cfg, candidate)]
        cap = scaled_limit(panel["step_limit"], scale)
        subset, gained, lost = [], [], []
        for row in panel["accepted"][:count]:
            before = outcome(src, V3_SHA256, task, row, panel["step_limit"], cap)
            before_wins += int(before)
            if compare:
                after = outcome(dest, sha, task, row, cap, cap)
                subset.append((before, after))
                if before != after:
                    (gained if after else lost).append(row["seed"])
        if compare:
            per_task[task] = dict(**paired(subset, "v6b"), gained_seeds=gained, lost_seeds=lost)
            pairs.extend(subset)
    if count == 20 and before_wins != (420 if suffix else 440):
        raise ValueError(f"V3 reference changed at scale={scale}: {before_wins}/1000")
    n = count * 50
    if not compare:
        print(f"[V6-B] Fixed Random reference V3={before_wins}/{n} at scale={scale}")
        return
    stats = paired(pairs, "v6b")
    improved = sum(t["net"] > 0 for t in per_task.values())
    declined = sum(t["net"] < 0 for t in per_task.values())
    stats.update(tasks_improved=improved, tasks_declined=declined, tasks_tied=50-improved-declined,
                 v3_rate=before_wins/n, v6b_rate=stats["v6b_success"]/n, delta_percentage_points=100*stats["net"]/n)
    preview = f"_preview_{count}" if count < 20 else ""
    path = out / f"v3_vs_v6b{suffix}{preview}.json"
    report = dict(protocol=PROTOCOL, domain="random", step_limit_scale=scale, v3_truncated=bool(suffix),
                  episodes_per_task=count, preview=bool(preview), panel_sha256=PANEL_SHA256,
                  v3_sha256=V3_SHA256, v6b_sha256=sha, overall=stats, tasks=per_task)
    write_json(path, report)
    print(f"[V6-B] Random 50 x {count}, scale={scale}, {path}")
    print(json.dumps(stats, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "verify", "schedule", "compare"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=20, choices=range(1, 21))
    parser.add_argument("--slots", type=int)
    parser.add_argument("--plan", type=Path)
    args = parser.parse_args()
    cfg = load_config()
    scale = float(os.environ["VLM_WAM_STEP_LIMIT_SCALE"])
    if scale not in (0.65, 1.0):
        parser.error("Expected scale 1.0 or 0.65")
    if args.stage == "verify":
        verify(args.out)
    elif args.stage == "schedule":
        write_json(args.plan, schedule(args.slots, args.count))
    else:
        if args.stage == "prepare":
            for key, expected in (("fastwam_checkpoint", FASTWAM_SHA256), ("dataset_stats", STATS_SHA256)):
                if file_sha256(cfg["paths"][key]) != expected:
                    raise ValueError(f"Unexpected FastWAM asset: {key}")
        audit(cfg, args.out, scale, args.count, args.stage == "compare")


if __name__ == "__main__":
    main()
