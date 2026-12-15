"""Fixed-panel V2/V3 diagnostics. No screening, training or evaluation writes."""
from collections import Counter
import hashlib
import json
from pathlib import Path

import yaml

from evaluation.run import PROTOCOL, write_json
from kit_config import ROOT

HERE = Path(__file__).resolve().parent
WEIGHTS = {
    "V2": ("mt_m1_50t_v2/checkpoints/step_008280.pt",
           "80a3ebcbc38febd30b500a18912b1d1d2e0d8ca543e72f8adfc9a374c3a1ca27"),
    "V3": ("mt_m1_50t_v3/checkpoints/step_010350.pt",
           "3fb3c563d847f1e39dacd70b86a0ce347e5e05de8c5d3811b9ac082d398e47e6"),
}


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def require(ok, message):
    if not ok:
        raise ValueError(str(message))


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def label(won):
    return "W" if won else "F"


def lock_case(base, record, limits):
    task, seed = record["task"], record["seed"]
    full, short = record["cap_full"], record["cap_short"]
    require(limits[task] == full and short == max(24, round(.65 * full)), record)
    require(not record["v2_original_short_reconstructed_from_retry"] and not record["v3_late_success"], record)
    folder = base / task / "random"
    archive = {}
    panel_dir = None
    for version, (_, sha) in WEIGHTS.items():
        matches = list(folder.glob(f"seed-100000-*/MT-M1+_{sha[:16]}/{seed}.json"))
        require(len(matches) == 1, f"{task}/{seed}/{version} expected one result, got {matches}")
        path = matches[0]
        require(panel_dir in (None, path.parents[1]), f"Mismatched panels for {task}/{seed}")
        panel_dir = path.parents[1]
        x = read(path)
        cap = short if version == "V2" else full
        expected = dict(task=task, seed=seed, head_sha256=sha, domain="random",
                        protocol=PROTOCOL, mode="MT-M1+", step_limit=cap)
        require(all(x.get(k) == v for k, v in expected.items()), f"Metadata changed: {path}")
        n, win = x["controls"], x["success"]
        require(type(win) is bool and type(n) is int and 0 < n <= cap and (win or n == cap)
                and not (win and n > short), f"Unexpected outcome: {path}")
        archive[version] = x

    panel = read(panel_dir / "panel.json")
    require((panel["task"], panel["domain"], panel["start_seed"]) == (task, "random", 100000), panel_dir)
    rows = [r for r in panel["accepted"] if r["seed"] == seed]
    require(len(rows) == 1, f"Missing or ambiguous accepted seed {seed} in {panel_dir}")
    row = rows[0]
    require(isinstance(row["episode"], int) and isinstance(row["scene"], dict) and row["instruction"].strip()
            and all(x["instruction"] == row["instruction"] for x in archive.values()), f"Panel changed: {task}/{seed}")
    require("".join(label(x["success"]) for x in archive.values()) == record["paired_outcome_065"], record)
    return dict(**record, row=row, archive=archive, panel=panel_dir.name)


def prepare(cfg, out):
    paths = cfg["paths"]
    runs, root = paths["output_dir"], paths["robotwin_root"]
    require(out.parent == runs / "diagnostics", f"Check site.yaml output_dir: {runs}")
    weights = {}
    for v, (name, sha) in WEIGHTS.items():
        path = runs / "training" / name
        require(digest(path) == sha, f"Checkpoint SHA256 mismatch: {path}")
        weights[v] = str(path)
    for key in ("fastwam_checkpoint", "dataset_stats", "qwen_dir", "backbone_root"):
        require(paths[key].exists(), paths[key])
    sample = read(HERE / "core.json")
    records = sample["records"]
    require(sample["protocol"] == PROTOCOL and sample["domain"] == "random" and
            len({(r["task"], r["seed"]) for r in records}) == 24 and
            Counter(r["paired_outcome_065"] for r in records) == {"WF": 15, "FW": 6, "WW": 3}, "Bad core panel")
    limits = yaml.safe_load((root / "task_config/_eval_step_limit.yml").read_text())
    cases = [lock_case(runs / "evaluation" / PROTOCOL, r, limits) for r in records]
    sources = [*sorted(HERE.glob("*.py")), ROOT / "evaluation/run.py", *sorted((ROOT / "policy").glob("*.py")),
               root / "task_config/demo_randomized.yml", root / "envs/_base_task.py", root / "envs/robot/robot.py",
               paths["fastwam_root"] / "experiments/robotwin/fastwam_policy/deploy_policy.py",
               paths["dataset_stats"], *(root / "envs" / (r["task"] + ".py") for r in records)]
    plan = dict(protocol=PROTOCOL, weights=weights, cases=cases,
                paths={k: str(paths[k]) for k in ("fastwam_checkpoint", "qwen_dir", "backbone_root")},
                sources={str(p): digest(p) for p in dict.fromkeys(sources)})
    target = out / "plan.json"
    if target.exists():
        require(read(target) == plan, "Inputs or code changed. Set a new RUN_NAME to prevent mixing results.")
    else:
        write_json(target, plan)
    print("Verified V2/V3 hashes, 24 original Random pairs and stored instructions.", flush=True)


def location(out, case, repeat, version):
    return out / case["task"] / str(case["seed"]) / f"r{repeat}" / version


def completed(folder, plan_id, case, repeat, version):
    marker = folder / "done.json"
    if not marker.is_file():
        return None
    try:
        meta = read(marker)
        old = case["archive"][version]
        checks = dict(plan_id=plan_id, task=case["task"], seed=case["seed"], repeat=repeat, version=version,
                      head_sha256=old["head_sha256"], instruction=old["instruction"], step_limit=old["step_limit"])
        if (all(meta.get(k) == v for k, v in checks.items())
                and digest(folder / "trace.npz") == meta["trace_sha256"]):
            return meta
    except (KeyError, ValueError, OSError):
        pass
    return None
