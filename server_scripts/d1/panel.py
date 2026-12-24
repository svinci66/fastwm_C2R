"""Pin the V3 panel, audit completeness and compare the isolated D1 EMA at full horizons."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
import yaml

S = Path(__file__).resolve().parent
BASE = S.parent
KIT = S / "code/vlm_wam_50task_kit"
if S.parent.name == "server_scripts":  # Local compare-b and CPU regression tests
    KIT = S.parents[1] / "vlm_wam_50task_kit"
sys.path.insert(0, str(KIT))
from evaluation.run import PROTOCOL, load_language, result_folder, task_list, write_json
from evaluation.v4 import episode_record, paired, read
from evaluation.v6b import FASTWAM_SHA256, PANEL_SHA256, STATS_SHA256, V3_SHA256, schedule
from kit_config import load_config
from policy.inference import file_sha256
from training.features import digest_object

FINAL = "checkpoints/step_010350.pt"
OLD = BASE / "training/mt_m1_50t_v3" / FINAL
NEW = S / "training/mt_m1_50t_v3_d1" / FINAL
# Sorted task names, then the archived accepted list in its original order.
V3_BITS = {8: "909bac74aff7ea629e911382809940ba14ae2725a6b4f0c0c1b8a5033251c800",
           20: "3cd2a5af89ece67e91bab1c07ec4be58e4b5b4f95525ada7bf5c59fb1cfefd45"}
B_SHA256 = "f9e25189e01a24ff03ced6c4d03ee486feee354b392eaeba0d4219a0a75fa0c4"
B_BITS = {8: "b9472ae6c0b626191f239212a8e36921e4b7b1d748cbf67cfc448d06a5e8a943",
          20: "223334132b10044737b31301e5280138680a173c3252e8365d39f729ca28e6ff"}
BOOTSTRAP = 20000
RNG_SEED = 20261224
BOUNDS_SENSITIVE = {"dump_bin_bigbin", "put_bottles_dustbin"}


def locked(path, value, create):
    if create and not path.exists():
        write_json(path, value)
    if read(path) != value:
        raise ValueError(f"Unexpected or modified evaluation input: {path}")


def setup(cfg, create):
    paths = cfg["paths"]
    if (paths["output_dir"] != S or Path(os.environ["WORK_DIR"]).resolve() / "runs" != BASE
            or Path(os.environ["VLM_WAM_FIXED_PANEL_DIR"]).resolve() != S / "random_panel"
            or os.environ["VLM_WAM_STEP_LIMIT_SCALE"] != "1.0"):
        raise ValueError("Expected isolated D1 output, fixed panel and full step limits")
    if create:
        for p, sha in [(paths["fastwam_checkpoint"], FASTWAM_SHA256),
                       (paths["dataset_stats"], STATS_SHA256), (OLD, V3_SHA256)]:
            if file_sha256(p) != sha:
                raise ValueError(f"Unexpected reference asset: {p}")
    root = paths["robotwin_root"]
    description = paths["description_root"] or root / "description"
    tasks = task_list(root, description, ["all"])
    limits = yaml.safe_load((root / "task_config/_eval_step_limit.yml").read_text())
    lang = load_language(description)[1]
    source = BASE / "training/mt_m1_50t_v4/random_panel"
    panels = {t: read(source / f"{t}.json") for t in tasks}
    if len(tasks) != 50 or digest_object(panels) != PANEL_SHA256:
        raise ValueError("Expected the archived V3 50 x 20 panel")
    for t, p in panels.items():
        if p["language"] != lang or p["step_limit"] != int(limits[t]):
            raise ValueError(f"Language or horizon changed for {t}")
        # This existing evaluator flag enables prefix reuse. It does not change the model.
        locked(S / "random_panel" / f"{t}.json", dict(p, v6b_scale=1.0), create)
    slots = int(os.environ["NUM_GPUS"]) * int(os.environ["PROCS_PER_GPU"])
    if int(os.environ["NUM_GPUS"]) != 8 or slots != 24:
        raise ValueError("Expected three evaluation workers per GPU")
    for count, remaining in [(8, 8), (20, 12)]:
        groups = schedule(slots, remaining)
        if sorted(t for group in groups for t in group) != tasks or not all(groups):
            raise ValueError("Shards must partition all 50 tasks exactly once")
        locked(S / f"shards_n{count}.json", groups, create)
    return panels


def folder(root, t, panel):
    cfg = {"paths": {"output_dir": root}}
    return result_folder(cfg, t, "random", 100000, panel["language"]["files_sha256"])


def preserve(path):
    if path.is_file():
        backup = path.with_name(f"{path.name}.stale.{time.time_ns()}")
        path.rename(backup)
        print(f"[d1] Preserved stale cache at {backup}")


def read_panel(root, sha, panels, count, *, resume=False):
    """A summary cannot stand in for the underlying episodes. Never touch an archived baseline."""
    if resume and (root != S or sha in (V3_SHA256, B_SHA256)):
        raise ValueError("Only the isolated D1 results may be repaired")
    missing, data = [], {}
    for task, panel in panels.items():
        dest = folder(root, task, panel)
        cache = dest / f"MT-M1+_{sha[:16]}"
        limit = panel["step_limit"]
        data[task] = []
        for i, row in enumerate(panel["accepted"][:count]):
            try:
                r = episode_record(dest, sha, task, row, limit)
                if (type(r["controls"]) is not int or type(r["chunks"]) is not int
                        or r["chunks"] != (r["controls"] + 23) // 24):
                    raise ValueError("Wrong action chunk count")
                if root == S:
                    first = r["initial"]
                    if (r["episode"] != row["episode"] or len(first["state"]) != 14
                            or not np.isfinite(np.asarray(first["state"], dtype=float)).all()
                            or len(first["rgb_sha256"]) != 64):
                        raise ValueError("Missing or invalid starting state")
            except (FileNotFoundError, ValueError, KeyError, TypeError, AttributeError) as exc:
                path = cache / f"{row['seed']}.json"
                missing.append((path, str(exc)))
                if resume:
                    preserve(path)
                    for n in (8, 20):
                        if i < n:
                            preserve(cache / f"summary_{n}.json")
            else:
                data[task].append(r["success"])
    if missing:
        path, reason = missing[0]
        print(f"[d1] Missing or invalid {len(missing)}/{len(panels)*count}, first {path} ({reason})", flush=True)
        return None
    return data


def verify_bits(data, expected):
    for n, digest in expected.items():
        bits = "".join(str(int(v)) for t in sorted(data) for v in data[t][:n])
        if hashlib.sha256(bits.encode()).hexdigest() != digest:
            raise ValueError(f"Archived V3 outcomes changed at 50 x {n}")


def baseline(panels, variant="A"):
    sha, expected = (V3_SHA256, V3_BITS) if variant == "A" else (B_SHA256, B_BITS)
    try:
        data = read_panel(BASE, sha, panels, 20)
        if data is None:
            raise ValueError("Incomplete V3 baseline. Check the shared files before continuing.")
        verify_bits(data, expected)
    except (ValueError, OSError) as exc:
        if variant == "A":
            raise SystemExit(str(exc)) from exc
        print(f"[d1] Optional B archive unavailable ({exc}). Use compare-b with the local paired CSV.")
        return None
    print(f"[d1] Verified V3 {variant} baseline on both prefixes, full {sum(map(sum, data.values()))}/1000")
    return data


def metrics(groups):
    rows = [x for group in groups for x in group]
    stats = paired(rows, "d1")
    net = [sum(int(b) - int(a) for a, b in group) for group in groups]
    n = len(rows)
    stats.update(v3_rate=stats["v3_success"]/n, d1_rate=stats["d1_success"]/n,
                 delta_percentage_points=100*stats["net"]/n,
                 tasks_improved=sum(d > 0 for d in net), tasks_declined=sum(d < 0 for d in net),
                 tasks_tied=net.count(0))
    rng = np.random.default_rng(RNG_SEED)
    sampled = rng.choice(net, (BOOTSTRAP, len(groups)), replace=True).sum(1)
    stats["task_bootstrap_delta_pp_95"] = np.percentile(100*sampled/n, [2.5, 97.5]).tolist()
    return stats


def make_report(panels, count, sha, trained, reference, actual, variant):
    if len(panels) != 50 or len(trained) != 46 or not trained.issubset(panels):
        raise ValueError("Expected 46 training tasks and four unseen tasks")
    pairs, tasks, identities = {}, {}, []
    for t in sorted(panels):
        panel = panels[t]
        rows = panel["accepted"][:count]
        split = "seen" if t in trained else "unseen"
        if len(rows) != count or len({r["seed"] for r in rows}) != count:
            raise ValueError(f"Incomplete or duplicate reference seeds for {t}")
        pairs[t] = list(zip(reference[t][:count], actual[t], strict=True))
        gained, lost = [], []
        for row, (a, b) in zip(rows, pairs[t], strict=True):
            identities.append((t, split, row["episode"], row["seed"], row["instruction"], panel["step_limit"]))
            if a != b:
                (gained if b else lost).append(row["seed"])
        tasks[t] = dict(**paired(pairs[t], "d1"), gained_seeds=gained, lost_seeds=lost, split=split)
    splits = {k: metrics([pairs[t] for t in tasks if tasks[t]["split"] == k]) for k in ("seen", "unseen")}
    # Historical runs do not retain the first observation. Identical panel IDs alone
    # cannot establish identical physical resets on the two offset-table tasks.
    sensitivity = metrics([pairs[t] for t in tasks if t not in BOUNDS_SENSITIVE])
    report = dict(protocol=PROTOCOL, domain="random", step_limit_scale=1.0, episodes_per_task=count,
                  preview=count == 8, panel_sha256=PANEL_SHA256, pairing_sha256=digest_object(identities),
                  v3_variant=variant, v3_sha256=V3_SHA256 if variant == "A" else B_SHA256, d1_sha256=sha,
                  fastwam_sha256=FASTWAM_SHA256, stats_sha256=STATS_SHA256, policy_seed=0,
                  bootstrap_draws=BOOTSTRAP, bootstrap_seed=RNG_SEED, overall=metrics(list(pairs.values())),
                  splits=splits, tasks=tasks, physical_reset_match="unknown for historical V3",
                  excluded_for_sensitivity=sorted(BOUNDS_SENSITIVE), without_bounds_sensitive=sensitivity)
    if count == 20 and variant == "A":
        seen = splits["seen"]
        if seen["v3_success"] != 410:
            raise ValueError("Expected V3 A to have 410 seen successes")
        report["suggest_second_seed"] = seen["net"] >= 19 and seen["retained"] >= 357
    return report


def save_report(root, report):
    version = "v3" if report["v3_variant"] == "A" else "v3b"
    suffix = "_preview_8" if report["preview"] else ""
    target = root / f"{version}_vs_d1{suffix}.json"
    locked(target, report, True)
    print(f"[d1] Verified paired report at {target}")
    print(json.dumps({k: report[k] for k in ("overall", "splits")}, indent=2))


def compare(panels, count, sha):
    actual = read_panel(S, sha, panels, count)
    if actual is None:
        raise SystemExit("No paired report emitted for an incomplete D1 panel. Rerun the launcher to resume.")
    trained = set(torch.load(NEW, weights_only=True, map_location="cpu", mmap=True)["config"]["tasks"])
    for variant in ("A", "B"):
        reference = baseline(panels, variant)
        if reference is not None:
            if variant == "A" and count == 20:
                prefix = {t: flags[:8] for t, flags in actual.items()}
                preview = make_report(panels, 8, sha, trained, reference, prefix, variant)
                locked(S / "v3_vs_d1_preview_8.json", preview, False)
            report = make_report(panels, count, sha, trained, reference, actual, variant)
            save_report(S, report)


def compare_b(source, paired_csv):
    """Reconstruct D1 from A's complete flip lists and the local, separately stored historical CSV."""
    report = read(source)
    count = report["episodes_per_task"]
    if count not in (8, 20) or report["v3_variant"] != "A":
        raise ValueError("Expected a D1 report paired with V3 A")
    panels, refs, trained = {}, {"A": {}, "B": {}}, set()
    with paired_csv.open(newline="") as stream:
        for row in csv.DictReader(stream):
            t = row["task"]
            if row["split"] == "seen":
                trained.add(t)
            panel = panels.setdefault(t, dict(accepted=[], step_limit=int(row["step_limit"])))
            rows = panel["accepted"]
            if (row["split"] != report["tasks"][t]["split"] or int(row["step_limit"]) != panel["step_limit"]
                    or row["preview"] != str(int(len(rows) < 8)) or len(rows) >= 20):
                raise ValueError(f"Archived panel order, split or horizon changed for {t}")
            rows.append(dict(seed=int(row["seed"]), episode=int(row["episode"]), instruction=row["instruction"]))
            for key in refs:
                if row[key] not in ("0", "1"):
                    raise ValueError(f"Invalid archived outcome for {t}")
                refs[key].setdefault(t, []).append(row[key] == "1")
    verify_bits(refs["A"], V3_BITS)
    verify_bits(refs["B"], B_BITS)
    actual = {}
    for t, panel in panels.items():
        task = report["tasks"][t]
        flips = set(task["gained_seeds"] + task["lost_seeds"])
        actual[t] = [a ^ (r["seed"] in flips) for a, r in
                     zip(refs["A"][t][:count], panel["accepted"][:count], strict=True)]
    # Check all row identities and reproduce A's full report before accepting the B comparison.
    sha = report["d1_sha256"]
    if make_report(panels, count, sha, trained, refs["A"], actual, "A") != report:
        raise ValueError("CSV does not reproduce the paired D1 report")
    return make_report(panels, count, sha, trained, refs["B"], actual, "B")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "ready", "compare", "compare-b"])
    parser.add_argument("--count", type=int, choices=[8, 20], default=20)
    parser.add_argument("--report", type=Path, help="Local copy of v3_vs_d1.json for compare-b")
    parser.add_argument("--paired", type=Path, help="Local historical paired.csv for compare-b")
    args = parser.parse_args()
    if args.mode == "compare-b":
        if not args.report or not args.paired:
            parser.error("compare-b requires --report and --paired")
        save_report(args.report.parent, compare_b(args.report, args.paired))
        return
    panels = setup(load_config(), args.mode == "prepare")
    if args.mode == "prepare":
        baseline(panels)
        return
    sha = file_sha256(NEW)
    if args.mode == "ready":
        if read_panel(S, sha, panels, args.count, resume=True) is None:
            raise SystemExit(3)
        return
    compare(panels, args.count, sha)


if __name__ == "__main__":
    main()
