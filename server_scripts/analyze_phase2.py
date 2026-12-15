#!/usr/bin/env python3
"""CPU-only Phase 2 follow-up. Never writes inside the original rollout directory."""
import argparse
from collections import Counter
import gzip
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

KIT = Path(__file__).resolve().parents[1] / "vlm_wam_50task_kit"
sys.path.insert(0, str(KIT))
from evaluation.phase2 import WEIGHTS, digest, label, location, read, require
from evaluation.phase2.report import GRIP, compare, first, load_episode, milestones, predictions

BIN = "dump_bin_bigbin"
FOCUS = {BIN: {100022, 100029, 100041, 100042, 100054, 100038},
         "place_empty_cup": {100011}, "place_object_stand": {100022}}
SIDES = ("L", "R")


def norm(a):
    return np.linalg.norm(a, axis=-1)


def rnd(x):
    return np.round(np.asarray(x, dtype=float), 4).tolist()


def at(mask, start=0, duration=1):
    if start is None:
        return None
    k = first(mask[start:], duration)
    return None if k is None else start + k


def display(x):
    return "-" if x is None else str(x)


def local_object_mm(d):
    # Inverse TCP rotation, quaternion order wxyz. Avoid apparent slip due to wrist rotation.
    q = d["tcp"][:, :, 3:].astype(float)
    require(np.allclose(norm(q), 1, atol=.002), "Invalid TCP quaternion")
    q /= norm(q)[..., None]
    v = 1000. * (d["objects"][:, :1, :3] - d["tcp"][:, :, :3])
    u = -q[..., 1:]
    t = 2 * np.cross(u, v)
    return v + q[..., :1] * t + np.cross(u, t)


def grip_events(g):
    # Hysteresis on the controller signal. No measured contact forces in Phase 2.
    events = []
    for i, value in enumerate(g):
        mode = "C" if value < .2 else "O" if value > .8 else None
        if mode is not None and (not events or events[-1][0] != mode):
            events.append((mode, i))
    return events


def lift_cycles(h, g, local):
    cycles, start = [], 0
    while start < len(h):
        up = at(h >= 30, start)
        if up is None:
            break
        down = at(h <= 15, up, 3)
        end = down if down is not None else len(h)-1
        peak = up + int(h[up:end+1].argmax())
        drop = at(h[:end+1] <= h[peak]-30, peak)
        stop = drop if drop is not None else end
        cycles.append(dict(up=up, peak=peak, peak_mm=rnd(h[peak]), drop30=drop, low=down,
                           reference_end=stop, grip_up=rnd(g[up]), grip_end=rnd(g[stop]),
                           max_grip=rnd(g[up:stop+1].max(0)),
                           object_in_tcp_drift_mm=rnd(norm(local[stop]-local[up]))))
        start = end + 1
    return cycles


def trajectory(task, data, cap):
    n = min(len(data["drive"]), cap+1)
    obj = data["objects"][:n, 0, :3].astype(float)*1000
    g = data["drive"][:n, GRIP]
    local = local_object_mm(data)[:n]
    height = obj[:, 2] - obj[0, 2]
    cycles = lift_cycles(height, g, local)
    result = dict(end=n-1, initial_mm=rnd(obj[0]), peak_mm=rnd(height.max()), peak_step=int(height.argmax()),
                  end_rise_mm=rnd(height[-1]), cycles=cycles, min_distance_mm=rnd(norm(local).min(0)),
                  grip={s: grip_events(g[:, j]) for j, s in enumerate(SIDES)},
                  events=milestones(task, data, n-1))
    if task == BIN:
        # Expert uses an intermediate placement around (0,-0.1) for a right-side start.
        dist = norm(obj[:, :2] - [0., -100.])
        up = cycles[0]["up"] if cycles else None
        # A low pass on the initial ascent is not a return to the middle of the table.
        retreat = np.maximum.accumulate(height) - height
        mid = at((dist <= 70) & (abs(height) <= 40) & (retreat >= 20), up, 3)
        result.update(mid_low=mid, mid_min_mm=rnd(dist[up:].min()) if up is not None else None,
                      left_near_after_mid=at(norm(local[:, 0]) < 100, mid, 3),
                      relift_after_mid=at(height >= 60, mid, 3))
    elif "target_offset" in data:
        offset = data["target_offset"][:n] * 1000.
        after = cycles[0]["up"] if cycles else 0
        closest = after + int(norm(offset[after:, :2]).argmin())
        result.update(closest_xy_step=closest, offset_mm=rnd(offset[closest]), grip_at_closest=rnd(g[closest]))
    return result


def action_gap(a, b):
    gap = abs(a-b)
    peaks = {}
    for side, base in zip(SIDES, (0, 7)):
        arm = gap[:, base:base+6]
        idx, joint = np.unravel_index(arm.argmax(), arm.shape)
        peaks[side] = dict(mae_rad=rnd(arm.mean()), max_rad=rnd(arm.max()), joint=int(joint+1),
                           offset=int(idx), grip_max=rnd(gap[:, base+6].max()))
    return peaks


def query_metrics(d, v):
    # Original prediction metrics use 24 steps. Additional peaks use the executed prefix.
    result = predictions(d)
    active = d["action_" + v]
    for i, row in enumerate(result):
        k = min(24, len(d["drive"])-1-row["step"])
        row["executed_steps"] = k
        row["same_obs"] = action_gap(d["action_V2"][i, :k], d["action_V3"][i, :k])
        if i:
            overlap = min(k, 8)
            row["new_vs_previous_plan"] = action_gap(active[i, :overlap], active[i-1, 24:24+overlap])
    return result


def paired(a, b, cap):
    info = compare(a, b, cap)
    n = info["through_step"]+1
    tcp = norm(a["tcp"][:n, :, :3]-b["tcp"][:n, :, :3])*1000.
    obj = norm(a["objects"][:n, 0, :3]-b["objects"][:n, 0, :3])*1000.
    q = abs(a["qpos"][:n]-b["qpos"][:n]).reshape(n, 2, 6)
    grip = abs(a["drive"][:n, GRIP]-b["drive"][:n, GRIP])
    info["first_mm"] = {str(t): [first(x >= t, 3) for x in (tcp[:, 0], tcp[:, 1], obj)]
                        for t in (2, 5, 10, 20)}
    anchor = info["first_mm"]["5"][2]
    stop = anchor if anchor is not None else n
    if stop:
        info["before_obj5"] = dict(through=stop-1, max_tcp_mm=rnd(tcp[:stop].max(0)),
                                   max_individual_joint_rad=rnd(q[:stop].max(0)),
                                   max_grip=rnd(grip[:stop].max(0)))
    if anchor:
        start = (anchor-1)//24*24
        info["to_obj5"] = {"query": start, "last_step": anchor}
        for v, d in zip(WEIGHTS, (a, b)):
            i, k = start//24, anchor-start
            info["to_obj5"][v] = dict(same_obs=action_gap(d["action_V2"][i, :k], d["action_V3"][i, :k]))
            if i:
                actual = d["action_" + v]
                info["to_obj5"][v]["new_vs_previous_plan"] = action_gap(
                    actual[i, :min(8, k)], actual[i-1, 24:24+min(8, k)])
    return info


def focus_trace(d):
    # A small numerical record for offline inspection. No RGB, prompts or checkpoints.
    return dict(tcp_mm=rnd(d["tcp"][:, :, :3]*1000), object_mm=rnd(d["objects"][:, 0, :3]*1000),
                object_in_tcp_mm=rnd(local_object_mm(d)), grip=rnd(d["drive"][:, GRIP]),
                joints_rad=rnd(d["qpos"]), object_quat=rnd(d["objects"][:, 0, 3:]),
                target_offset_mm=rnd(d["target_offset"]*1000) if "target_offset" in d else None)


def same_run(a, b, cap):
    info = compare(a, b, cap)
    n = info["through_step"] + 1
    info["max_object_mm"] = rnd(1000*norm(a["objects"][:n, 0, :3] - b["objects"][:n, 0, :3]).max())
    info["max_tcp_mm"] = rnd(1000*norm(a["tcp"][:n, :, :3] - b["tcp"][:n, :, :3]).max())
    info["same_steps"] = len(a["drive"]) == len(b["drive"])
    return info


def compact(v, entry, task):
    tr = entry["short"]
    ev = tr["events"]
    motion = []
    for c in tr["cycles"][:4]:
        motion.append(f"{c['up']}>{c['peak']}({c['peak_mm']:.0f})>{display(c['low'])}")
    grips = []
    for s, events in tr["grip"].items():
        seq = ",".join(f"{mode}{i}" for mode, i in events if i) or "-"
        grips.append(s + "=" + seq[:65])
    if task == BIN:
        target = (f"mid={display(tr['mid_low'])} Lnear={display(tr['left_near_after_mid'])} "
                  f"up60={display(tr['relift_after_mid'])} z1m={display(ev['bin_high'])}")
    else:
        target = (f"align={display(ev['aligned'])} closestXYZ={tr['offset_mm']}@{tr['closest_xy_step']}")
    detail = ""
    if tr["cycles"]:
        c = tr["cycles"][0]
        detail = (f" first@{c['reference_end']} driftLR={c['object_in_tcp_drift_mm']} "
                  f"grip={c['grip_up']}->{c['grip_end']}")
    if "full" in entry:
        full = entry["full"]
        key = "bin_high" if task == BIN else "aligned"
        detail += f" full_peak={full['peak_mm']:.0f} full_target={display(full['events'][key])}"
    return (f" {v} peak={tr['peak_mm']:.0f}@{tr['peak_step']} cycles={len(tr['cycles'])} "
            f"{'|'.join(motion) or '-'} {' '.join(grips)} {target}{detail}")


def near_query(row):
    def peak(key):
        if key not in row:
            return "-"
        arm = max(SIDES, key=lambda s: row[key][s]["max_rad"])
        z = row[key][arm]
        grip = max(row[key][s]["grip_max"] for s in SIDES)
        return f"{arm}{z['joint']}={z['max_rad']:.4f}/{grip:.3f}"
    return f"{peak('same_obs')} rev={peak('new_vs_previous_plan')}"


def analyze(root, plan_id, case):
    task, seed, cap = case["task"], case["seed"], case["cap_short"]
    focus = seed in FOCUS.get(task, set())
    data, models, repeat = {}, {}, {}
    for v in WEIGHTS:
        def load(rep):
            return load_episode(location(root, case, rep, v), case, rep, v, plan_id)
        old, a = load(1)
        meta, b = load(2)
        require(old["object_names"] == meta["object_names"], "Object order changed across repeats")
        repeat[v] = same_run(a, b, cap)
        repeat[v]["outcome_match"] = old["short_win"] == meta["short_win"]
        data[v] = b
        models[v] = dict(win=meta["short_win"], controls=meta["controls"],
                         expert_exact=bool(meta["expert"][-1]["solved"] and
                                           meta["expert"][-1]["scene"] == case["row"]["scene"]),
                         short=trajectory(task, b, cap), queries=query_metrics(b, v))
        if meta["controls"] > cap:
            models[v]["full"] = trajectory(task, b, meta["controls"])
        if focus:
            models[v]["series"] = focus_trace(b)
        del a
    info = paired(data["V2"], data["V3"], cap)
    observed = "".join(label(models[v]["win"]) for v in WEIGHTS)
    result = dict(task=task, seed=seed, cap=cap, expected=case["paired_outcome_065"], observed=observed,
                  focus=focus, repeat=repeat, pair=info, models=models)
    lines = []
    if focus:
        mm = info["first_mm"]
        times = lambda key: "/".join(display(i) for i in mm[key])
        x = models["V2"]["short"]["initial_mm"][0]
        lines.append(f"{task}/{seed} {observed} init={info['initial']['match']} x0={x:.0f} "
                     f"first5(L/R/obj)={times('5')} first20={times('20')}")
        lines.extend(compact(v, models[v], task) for v in WEIGHTS)
        if "to_obj5" in info:
            window = info["to_obj5"]
            lines.append(f" query@{window['query']} through obj5@{window['last_step']} " +
                         " | ".join(v + "obs " + near_query(window[v]) for v in WEIGHTS))
    return result, lines


def publish(path, payload):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(payload)
    Path(f.name).replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, help="Phase 2 directory with plan.json and r1/r2 trajectories")
    args = parser.parse_args()
    work = Path(os.environ.get("WORK_DIR", KIT.parents[1]))
    root = (args.root or work / "runs/diagnostics/phase2_core").resolve()
    out = root.with_name(root.name + "_detail")
    plan = read(root / "plan.json")
    plan_id = digest(root / "plan.json")
    reference = read(KIT / "evaluation/phase2/core.json")["records"]
    require(len(plan["cases"]) == len(reference) == 24, "Expected the 24-pair core panel")
    cases, detail = [], []
    for i, (case, ref) in enumerate(zip(plan["cases"], reference), 1):
        require(all(case.get(k) == v for k, v in ref.items()), "Unexpected core sample")
        for v, (_, sha) in WEIGHTS.items():
            require(case["archive"][v]["head_sha256"] == sha, "Unexpected archived weight")
        print(f"Checking {i}/24 {case['task']}/{case['seed']}", file=sys.stderr, flush=True)
        result, lines = analyze(root, plan_id, case)
        cases.append(result)
        detail.extend(lines)
    require(sum(c["focus"] for c in cases) == 8, "Missing focus sample")
    runs = [c["repeat"][v] for c in cases for v in WEIGHTS]
    lines = ["===== BEGIN ROBOTWIN PHASE2 DETAIL =====",
             f"verified=96/96 r2={dict(Counter(c['observed'] for c in cases))} "
             f"r2_initial={sum(c['pair']['initial']['match'] for c in cases)}/24 "
             f"repeat_outcome={sum(r['outcome_match'] for r in runs)}/48 "
             f"repeat_max_obj_and_tcp_under_1mm_same_length="
             f"{sum(r['same_steps'] and max(r['max_object_mm'],r['max_tcp_mm']) < 1 for r in runs)}/48",
             "r2 short window, mm; first5/20 = 3 steps; cycles = up30>peak(mm)>low15.",
             "L/R C<0.2 O>0.8 commands; mid=low near center; first@ = drop30 or cycle end.",
             "query = largest single-joint gap (rad)/max gripper gap; rev = active replan vs prior forecast.",
             *detail, "===== END ROBOTWIN PHASE2 DETAIL ====="]
    text = "\n".join(lines) + "\n"
    blob = json.dumps(dict(plan_sha256=plan_id, cases=cases), allow_nan=False,
                      separators=(",", ":")).encode()
    out.mkdir(exist_ok=True)
    publish(out / "detail.json.gz", gzip.compress(blob))
    publish(out / "summary.txt", text.encode())
    print(f"Saved to {out}", file=sys.stderr)
    print(text, end="")


if __name__ == "__main__":
    main()
