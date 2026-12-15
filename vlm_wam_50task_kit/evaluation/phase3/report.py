"""CPU-only protocol audit. Unmatched prefixes and failed placebos cannot count as rescues."""

import gzip
import json
from pathlib import Path
import traceback

import numpy as np

from evaluation.phase2 import label, location
from evaluation.phase2.report import ARM, GRIP, first, load_episode, milestones
from . import BIN, digest, finished, folder, require, variants, write_json


def load(out, case, name, plan_id):
    path = folder(out, case, name)
    meta = finished(path, plan_id, case, name)
    require(meta, f"Missing/corrupt: {path}")
    with np.load(path / "trace.npz", allow_pickle=False) as f:
        d = {k: f[k] for k in f.files}
    n = meta["controls"]
    steps = np.arange(0, n, 24)
    require(
        0 < n <= case["cap_full"]
        and (meta["success"] or n == case["cap_full"])
        and meta["short_win"] == (meta["success"] and n <= case["cap_short"])
        and np.array_equal(d["step"], steps)
        and all(len(d[k]) == n + 1 for k in ("drive", "objects", "tcp", "qpos", "success"))
        and not d["success"][:-1].any()
        and bool(d["success"][-1]) == meta["success"]
        and all(len(d[k]) == len(steps) for k in ("rgb", "state", "route", "action_V2", "action_V3"))
        and d["executed"].shape == (n, 14),
        path,
    )
    for i, s in enumerate(steps):
        expected = 0 if s not in variants(case)[name] else 3 if name == "sham" else 2
        key = "action_V2" if expected == 2 else "action_V3"
        require(
            d["route"][i] == expected and np.array_equal(d["executed"][s : s + 24], d[key][i, : min(n - s, 24)]),
            f"Bad route {path}@{s}",
        )
    return meta, d


def prefix(a, b, s):
    # State s and observation s included. Actions use the half-open interval [0,s).
    if min(len(a["drive"]), len(b["drive"])) <= s:
        return ["ended"]
    count = int(np.searchsorted(a["step"], s, side="right"))
    fail = []
    for key in ("step", "rgb", "state", "action_V2", "action_V3"):
        if not np.array_equal(a[key][:count], b[key][:count]):
            fail.append(key)
    for key in ("drive", "tcp", "objects", "qpos", "success"):
        if not np.array_equal(a[key][: s + 1], b[key][: s + 1]):
            fail.append(key)
    if "executed" in a and not np.array_equal(a["executed"][:s], b["executed"][:s]):
        fail.append("executed")
    return fail


def match_run(meta, a, other, b):
    diff = prefix(a, b, min(meta["controls"], other["controls"]))
    diff.extend(k for k in ("controls", "success", "short_win", "object_names") if meta[k] != other[k])
    return diff


def exact(meta, case):
    last = meta["expert"][-1]
    return last["solved"] and last["scene"] == case["row"]["scene"]


def local_mm(d, arm, n):
    # Rotate the object offset into the active TCP frame (wxyz).
    tcp = d["tcp"][:n, arm].astype(float)
    q = tcp[:, 3:]
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    v = 1000.0 * (d["objects"][:n, 0, :3] - tcp[:, :3])
    t = 2 * np.cross(-q[:, 1:], v)
    return v + q[:, :1] * t + np.cross(-q[:, 1:], t)


def events(task, d, cap):
    stop = min(cap, len(d["drive"]) - 1)
    info = milestones(task, d, stop)
    p = d["objects"][: stop + 1, 0, :3]
    g = d["drive"][: stop + 1, GRIP]
    h = (p[:, 2] - p[0, 2]) * 1000
    # Use the original side even if the intervention changes which hand reaches first.
    arm = int(p[0, 0] > 0)
    rel = local_mm(d, arm, stop + 1)
    info.update(side="LR"[arm], hold=0, jump=None, max_local_mm=None, observed_transitions=0)
    u = info["lift3cm"]
    if u is not None:
        below = first(h[u:] < 30)
        info["hold"] = below if below is not None else len(h) - u
        delta = np.linalg.norm(np.diff(rel[u - 1 : u + 24], axis=0), axis=1)
        closed = g[u - 1 : u + 24, arm] < 0.2
        mask = closed[:-1] & closed[1:]
        jump = first((delta > 50) & mask)
        info.update(
            jump=None if jump is None else u + jump,
            observed_transitions=len(delta),
            closed_transitions=int(mask.sum()),
            max_local_mm=round(float(delta.max()), 3),
        )
    if task == BIN:
        right = info["close_right"]
        opened = first((np.arange(len(g)) > right) & (g[:, 1] > 0.8)) if right is not None else None
        again = first((np.arange(len(g)) > opened) & (g[:, 1] < 0.2)) if opened is not None else None
        left = info["close_left"]
        lift = first((np.arange(len(g)) >= left) & (h >= 30) & (g[:, 0] < 0.2)) if left is not None else None
        info.update(
            right_open=opened,
            right_again=again,
            left_closed_lift=lift,
            xy_150_170_mm=np.round(np.median(p[150:171, :2], axis=0) * 1000, 2).tolist() if stop >= 170 else None,
        )
    return info


def compact(e):
    text = f"lift={e['lift3cm']} hold={e['hold']} jump={e['jump']}"
    if "bin_high" in e:
        text += (
            f" R2={e['right_again']} L={e['close_left']} Lup={e['left_closed_lift']}"
            f" high={e['bin_high']} balls={e['max_balls_in_band']}"
        )
    else:
        text += f" align={e['aligned']} minXYcm={e['min_xy_cm']}"
    return text.replace("None", "-")


def series(d):
    """Compact evidence for offline analysis. No images, paths, prompts or raw actions."""

    def mm(x):
        return np.round(x.astype(float) * 1000, 3).tolist()

    data = dict(
        object_mm=mm(d["objects"][:, 0, :3]),
        tcp_mm=mm(d["tcp"][:, :, :3]),
        object_quat=np.round(d["objects"][:, 0, 3:].astype(float), 5).tolist(),
        grip=np.round(d["drive"][:, GRIP].astype(float), 4).tolist(),
        object_in_tcp_mm=np.round(
            np.stack([local_mm(d, arm, len(d["drive"])) for arm in (0, 1)], axis=1), 3
        ).tolist(),
        query_steps=d["step"].tolist(),
        routes=d["route"].tolist(),
    )
    if "target_offset" in d:
        data["target_offset_mm"] = mm(d["target_offset"])
    return data


def analyze(out, case, plan, plan_id):
    task, seed, role = case["task"], case["seed"], case["role"]
    base, a = load(out, case, "base", plan_id)
    sham, b = load(out, case, "sham", plan_id)
    problems = match_run(base, a, sham, b)
    if not exact(base, case) or not exact(sham, case):
        problems.append("expert")
    if any(s >= base["controls"] for s in case["steps"]):
        problems.append("schedule_unreached")
    archived = None
    if case["reference"]:
        path = location(Path(plan["source"]), case, 2, "V3")
        old, ref = load_episode(path, case, 2, "V3", plan["source_id"])
        require(old["trace_sha256"] == case["reference"]["V3"]["trace_sha256"], "Reference trace changed")
        archived = match_run(old, ref, base, a)
        del ref
    e = events(task, a, case["cap_full"])
    control = role in ("control", "handoff_control")
    if base["short_win"] != control or (not control and base["success"]):
        problems.append("baseline_outcome")
    if role == "handoff_control" and not (
        e["side"] == "R"
        and e["right_open"] is not None
        and e["close_left"] is not None
        and e["right_open"] <= 168 < e["close_left"]
        and (e["right_again"] is None or e["right_again"] > e["close_left"])
    ):
        problems.append("no_matching_handoff")
    if role in ("handoff", "transfer") and not (
        e["side"] == "R"
        and e["right_again"] is not None
        and e["right_open"] <= 168 < e["right_again"]
        and (e["close_left"] is None or e["close_left"] > case["cap_short"])
    ):
        problems.append("handoff_not_reproduced")
    if role == "grasp" and e["lift3cm"] is not None:
        problems.append("grasp_failure_not_reproduced")
    if role == "carry" and e["jump"] is None:
        problems.append("carry_failure_not_reproduced")
    ref_status = "n/a" if archived is None else "exact" if not archived else ",".join(archived)
    lines = [
        f"{task}/{seed} {role} base={label(base['short_win'])}/{label(base['success'])}@{base['controls']} "
        f"checks={','.join(problems) or 'ok'} r2={ref_status} {compact(e)}"
    ]
    result = dict(
        task=task,
        seed=seed,
        role=role,
        cap_short=case["cap_short"],
        baseline=base,
        sham=sham,
        problems=problems,
        r2_differences=archived,
        full=e,
        short=events(task, a, case["cap_short"]),
        swaps=[],
    )
    traces = {"base": series(a)}
    del b
    for s in case["steps"]:
        meta, d = load(out, case, f"swap_{s}", plan_id)
        diff = prefix(a, d, s)
        if not exact(meta, case):
            diff.append("expert")
        if base["object_names"] != meta["object_names"]:
            diff.append("objects_order")
        n = max(0, min(24, meta["controls"] - s))
        gap = None
        if n:
            delta = np.abs(d["action_V2"][s // 24, :n] - d["action_V3"][s // 24, :n])
            gap = dict(
                joint_mae=float(delta[:, ARM].mean()),
                grip_max=float(delta[:, GRIP].max()),
                left_mae=float(delta[:, :6].mean()),
                right_mae=float(delta[:, 7:13].mean()),
            )
            if not delta.any():
                diff.append("identical_actions")
        else:
            diff.append("not_applied")
        valid = not problems and not diff
        short = events(task, d, case["cap_short"])
        full = events(task, d, case["cap_full"])
        if not valid:
            status = "excluded"
        elif control:
            status = "kept" if meta["short_win"] else "lost"
        else:
            status = "rescued" if meta["short_win"] else "late" if meta["success"] else "failed"
        result["swaps"].append(
            dict(
                query=s,
                executed=n,
                meta=meta,
                prefix_errors=diff,
                valid=valid,
                status=status,
                r2_exact=archived == [],
                short=short,
                full=full,
                action_gap=gap,
            )
        )
        lines.append(
            f"  @{s} n={n} {status} {label(meta['short_win'])}/{label(meta['success'])}@{meta['controls']} "
            f"prefix={','.join(diff) or 'ok'} {compact(full)}"
        )
        traces[f"swap_{s}"] = series(d)
        del d
    return result, lines, traces


def summarize(out, plan, plan_id):
    reports, errors, trajectories = [], [], {}
    lines = [
        "===== BEGIN ROBOTWIN PHASE3 =====",
        "W/F = 65% / full. Events through full cap. R2 = 2nd right close, Lup = left closed and raised.",
        "Prefix, placebo and baseline failures excluded. r2=exact checks the separate Phase 2 V3 reference.",
    ]
    if not any(c["role"] == "handoff_control" for c in plan["cases"]):
        lines.append("No long historical WW handoff control available. Do not infer handoff safety.")
    for case in plan["cases"]:
        try:
            report, rows, traces = analyze(out, case, plan, plan_id)
            trajectories[f"{case['task']}/{case['seed']}"] = traces
            reports.append(report)
            lines.extend(rows)
        except Exception as exc:
            traceback.print_exc()
            errors.append(f"{case['task']}/{case['seed']} {exc}")
    swaps = [x for report in reports for x in report["swaps"]]
    valid = [x for x in swaps if x["valid"]]
    hits = [(r["task"], r["seed"], x["query"]) for r in reports for x in r["swaps"] if x["status"] == "rescued"]
    losses = [(r["task"], r["seed"], x["query"]) for r in reports for x in r["swaps"] if x["status"] == "lost"]
    lines.extend(f"ERROR {err}" for err in errors)
    lines.append(
        f"cases={len(reports)}/{len(plan['cases'])} valid_swaps={len(valid)}/{len(swaps)} "
        f"rescues={hits} control_losses={losses}"
    )
    lines.append("INCOMPLETE" if errors else "REVIEW EXCLUSIONS" if len(valid) != len(swaps) else "COMPLETE")
    lines.append("===== END ROBOTWIN PHASE3 =====")
    text = "\n".join(lines) + "\n"
    summary = dict(plan_id=plan_id, cases=reports, errors=errors, expected_cases=len(plan["cases"]))
    write_json(out / "summary.json", summary)
    temp = out / "phase3_detail.partial.gz"
    with gzip.open(temp, "wt", encoding="utf8") as stream:
        json.dump(dict(**summary, trajectories=trajectories), stream, allow_nan=False, separators=(",", ":"))
    temp.replace(out / "phase3_detail.json.gz")
    (out / "summary.txt").write_text(text)
    print(text, end="")
    print("Return:", out / "phase3_detail.json.gz")
    return int(bool(errors))
