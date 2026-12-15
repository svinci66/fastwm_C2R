"""Predeclared, single-query interventions on the Phase 2 Random panel."""

from pathlib import Path

from evaluation.phase2 import WEIGHTS, completed, digest, location, lock_case, read, require, write_json
from evaluation.run import PROTOCOL
from kit_config import ROOT

HERE = Path(__file__).resolve().parent
BIN = "dump_bin_bigbin"
CUP = "place_empty_cup"
STAND = "place_object_stand"
# One fresh V3 baseline and one V3 routing placebo per scene. Every swap is a separate reset.
SPECS = (
    (BIN, 100054, "handoff", [168, 144, 192]),
    (BIN, 100041, "transfer", [72, 96, 120, 168]),
    (BIN, 100022, "grasp", [24, 48, 72]),
    (STAND, 100022, "grasp", [24, 48, 72]),
    (CUP, 100011, "carry", [72, 96]),
    (BIN, 100038, "control", [24, 48, 72]),
    (STAND, 100008, "control", [24, 48, 72]),
    (CUP, 100000, "control", [72, 96]),
)


def variants(case):
    return {"base": [], "sham": case["steps"], **{f"swap_{s}": [s] for s in case["steps"]}}


def folder(out, case, name):
    return out / case["task"] / str(case["seed"]) / name


def finished(path, plan_id, case, name):
    try:
        meta = read(path / "done.json")
        expected = dict(
            plan_id=plan_id,
            task=case["task"],
            seed=case["seed"],
            variant=name,
            steps=variants(case)[name],
            cap=case["cap_full"],
        )
        if all(meta.get(k) == v for k, v in expected.items()) and meta["trace_sha256"] == digest(
            path / "trace.npz"
        ):
            return meta
    except (OSError, KeyError, ValueError, TypeError):
        pass
    return None


def extra_control(runs, example):
    # Original 20-seed panel only. No new screening. Select before any Phase 3 rollouts.
    base = runs / "evaluation" / PROTOCOL
    src = base / BIN / "random" / example["panel"]
    panel = read(src / "panel.json")
    for row in sorted(panel["accepted"][:20], key=lambda r: r["seed"]):
        seed = row["seed"]
        files = [src / ("MT-M1+_" + sha[:16]) / f"{seed}.json" for _, sha in WEIGHTS.values()]
        if not all(p.is_file() for p in files):
            continue
        a, b = map(read, files)
        if not all(x["success"] and 168 < x["controls"] <= 390 for x in (a, b)):
            continue
        if a["step_limit"] != 390 or b["step_limit"] != 600:
            continue
        record = dict(
            task=BIN,
            seed=seed,
            paired_outcome_065="WW",
            cap_short=390,
            cap_full=600,
            v2_original_short_reconstructed_from_retry=False,
            v3_late_success=False,
        )
        case = lock_case(base, record, {BIN: 600})
        require(case["panel"] == example["panel"], "Changed handoff panel")
        return dict(case, role="handoff_control", steps=[168], reference=None)
    return None


def prepare(cfg, out, source):
    paths = cfg["paths"]
    runs = paths["output_dir"]
    require(
        out.parent == runs / "diagnostics" and source.parent == out.parent and source != out,
        "Use separate Phase 2 and Phase 3 run names within runs/diagnostics",
    )
    ref = read(source / "plan.json")
    ref_id = digest(source / "plan.json")
    require(ref["protocol"] == PROTOCOL, "Protocol changed")
    for key, value in ref["paths"].items():
        require(str(paths[key]) == value and paths[key].exists(), f"Changed Phase 2 asset: {key}")
    for version, (name, sha) in WEIGHTS.items():
        ckpt = runs / "training" / name
        require(str(ckpt) == ref["weights"][version] and digest(ckpt) == sha, ckpt)
    for path, sha in ref["sources"].items():
        require(digest(Path(path)) == sha, f"Phase 2 source changed: {path}")
    require(
        str(ROOT / "evaluation/run.py") in ref["sources"]
        and str(paths["robotwin_root"] / "envs/_base_task.py") in ref["sources"]
        and str(paths["dataset_stats"]) in ref["sources"],
        "Phase 2 site mismatch",
    )
    records = read(HERE.parent / "phase2/core.json")["records"]
    require(
        len(records) == len(ref["cases"]) == 24
        and all(all(c[k] == v for k, v in r.items()) for r, c in zip(records, ref["cases"])),
        "Unexpected Phase 2 core",
    )
    index = {(c["task"], c["seed"]): c for c in ref["cases"]}
    cases = []
    for task, seed, role, steps in SPECS:
        case = index[task, seed]
        checks = {}
        for v, (_, sha) in WEIGHTS.items():
            path = location(source, case, 2, v)
            meta = completed(path, ref_id, case, 2, v)
            require(
                meta
                and meta["head_sha256"] == sha
                and meta["short_win"] == (v == "V2" or role == "control")
                and meta["expert"][-1]["solved"]
                and meta["expert"][-1]["scene"] == case["row"]["scene"],
                f"Unexpected Phase 2 r2 result: {path}",
            )
            checks[v] = {k: meta[k] for k in ("trace_sha256", "controls", "short_win", "success")}
        require(checks["V3"]["controls"] > max(steps), "Phase 2 ended before intervention")
        cases.append(dict(case, role=role, steps=steps, reference=checks))
    extra = extra_control(runs, cases[0])
    if extra:
        cases.append(extra)
    # Keep each baseline and all its variants on one GPU.
    loads = [0] * 4
    for case in sorted(cases, key=lambda x: -len(variants(x)) * x["cap_full"]):
        case["shard"] = loads.index(min(loads))
        loads[case["shard"]] += len(variants(case)) * case["cap_full"]
    plan = dict(
        experiment="phase3-single-query-v1",
        protocol=PROTOCOL,
        source=str(source),
        source_id=ref_id,
        weights=ref["weights"],
        cases=cases,
        sources={p.name: digest(p) for p in sorted(HERE.glob("*.py"))},
    )
    dst = out / "plan.json"
    if dst.exists():
        require(read(dst) == plan, "Inputs or code changed. Choose a new RUN_NAME.")
    else:
        write_json(dst, plan)
    print(
        f"Verified Phase 2 r2. {len(cases)} cases, {sum(len(variants(c)) for c in cases)} episodes. "
        f"Long WW control candidate: {extra['seed'] if extra else 'none'}.",
        flush=True,
    )
