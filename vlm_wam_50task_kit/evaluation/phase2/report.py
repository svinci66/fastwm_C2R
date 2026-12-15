"""CPU-only analysis. Frame 0 precedes the first action. No padding past termination."""
from collections import Counter
import traceback

import numpy as np
from PIL import Image, ImageDraw

from . import WEIGHTS, completed, label, location, require, write_json

ARM = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
GRIP = [6, 13]


def first(mask, k=1):
    mask = np.asarray(mask, dtype=bool)
    if mask.size < k:
        return None
    hits = np.flatnonzero(np.convolve(mask.astype(int), np.ones(k, int), "valid") == k)
    return int(hits[0]) if len(hits) else None


def panels(x):
    return [float(a.mean()) for a in (x[..., :16, :], x[..., 16:, :10], x[..., 16:, 10:])]


def predictions(d):
    rows = []
    for i, step in enumerate(d["step"]):
        a, b = (d["action_" + v][i, :24] for v in WEIGHTS)
        joint = abs(a[:, ARM] - b[:, ARM]).mean(axis=1)
        gap = abs(a[:, GRIP] - b[:, GRIP])
        flip = (a[:, GRIP] > .5) != (b[:, GRIP] > .5)
        rows.append(dict(step=int(step), arm_mae=float(joint.mean()), grip_mae=float(gap.mean()),
                         grip_flips=int(flip.sum()), first_flip=first(flip.any(axis=1)),
                         arm_offset=first(joint >= .05, 3), grip_offset=first(gap.max(axis=1) >= .25, 3),
                         latent_mae=panels(abs(d["latent_V2"][i] - d["latent_V3"][i])),
                         gate_v2=panels(d["gate_V2"][i]), gate_v3=panels(d["gate_V3"][i])))
    return rows


def first_prediction(queries, through):
    # The 0-based action at offset j drives the transition to state step+j+1.
    # Ignore forecasts that would need actions past the common trajectory.
    result = {}
    for key in ("arm_offset", "grip_offset", "first_flip"):
        need = 1 if key == "first_flip" else 3
        result[key] = next((q["step"] + q[key] + 1 for q in queries
                            if q[key] is not None and q["step"] + q[key] + need <= through), None)
    return result


def milestones(task, d, stop):
    # Geometric conditions at control boundaries. Success comes exclusively from the simulator.
    pos = d["objects"][:stop+1, :, :3]
    z = pos[:, 0, 2]
    grip = d["drive"][:stop+1, GRIP]
    events = dict(close_left=first(grip[:, 0] < .2), close_right=first(grip[:, 1] < .2),
                  lift3cm=first(z - z[0] >= .03), max_rise_cm=round(float(z.max() - z[0]) * 100, 2))
    if task == "dump_bin_bigbin":
        heights = pos[:, 2:, 2]
        count = ((heights >= .13) & (heights <= .25)).sum(axis=1)
        events.update(bin_high=first(z >= 1.), max_balls_in_band=int(count.max()))
    elif task == "grab_roller":
        events.update(both_closed=first((grip < .2).all(axis=1)), roller_high=first(z > .8))
    else:
        delta = abs(d["target_offset"][:stop+1])
        xy = np.linalg.norm(delta[:, :2], axis=1)
        events.update(min_xy_cm=round(float(xy.min()) * 100, 2))
        if task == "beat_block_hammer":
            events.update(aligned=first((delta[:, :2] < .02).all(axis=1)),
                          contact=first(d["contact"][:stop+1]))
        else:
            aligned = ((xy < .035) & (delta[:, 2] < .015) if task == "place_empty_cup"
                       else (delta[:, :2] < .03).all(axis=1))
            events.update(aligned=first(aligned), aligned_open=first(aligned & (grip > .8).all(axis=1)))
    return events


def compare(a, b, cap):
    n = min(cap + 1, len(a["drive"]), len(b["drive"]))
    diff = lambda k: np.abs(a[k][:n] - b[k][:n])
    tcp = np.linalg.norm(diff("tcp")[:, :, :3], axis=2).max(axis=1)
    obj = np.linalg.norm(diff("objects")[:, 0, :3], axis=1)
    initial = dict(rgb_equal=bool(np.array_equal(a["rgb"][0], b["rgb"][0])),
                   rgb_mae=float(np.abs(a["rgb"][0].astype(float) - b["rgb"][0]).mean()),
                   state_max=float(abs(a["state"][0] - b["state"][0]).max()),
                   qpos_max=float(diff("qpos")[0].max()), tcp_mm=float(tcp[0] * 1000),
                   objects_mm=float(np.linalg.norm(diff("objects")[0, :, :3], axis=1).max()),
                   quat_sign_invariant_max=float(max(
                       np.minimum(np.linalg.norm(a[k][0, :, 3:] - b[k][0, :, 3:], axis=1),
                                  np.linalg.norm(a[k][0, :, 3:] + b[k][0, :, 3:], axis=1)).max()
                       for k in ("objects", "tcp"))))
    initial["match"] = (initial["rgb_equal"] and initial["state_max"] == 0
                        and initial["qpos_max"] <= 1e-5 and initial["tcp_mm"] <= .1
                        and initial["objects_mm"] <= .1 and initial["quat_sign_invariant_max"] <= 1e-4)
    first_steps = dict(qpos=first(diff("qpos").mean(axis=1) >= .05, 3),
                       grip=first(diff("drive")[:, GRIP].max(axis=1) >= .25, 3),
                       tcp=first(tcp >= .02, 3), obj=first(obj >= .02, 3))
    same_input = initial["rgb_equal"] and initial["state_max"] == 0
    replay = {v: float(abs(a["action_" + v][0] - b["action_" + v][0]).max())
              for v in WEIGHTS} if same_input else None
    return dict(initial=initial, through_step=n-1, first=first_steps, same_input_action_max=replay)


def show(n):
    return "-" if n is None else str(n)


def save_sheet(path, data, divergence):
    # Up to four query times around the earliest sustained difference plus each final query.
    anchor = min((s for s in divergence.values() if s is not None), default=0) // 24
    last = min(len(d["step"]) for d in data.values()) - 1
    indices = sorted({0, max(0, anchor-1), min(anchor, last), min(anchor+1, last)})
    sheet = Image.new("RGB", (960, (len(indices)+1)*206), "#191d27")
    draw = ImageDraw.Draw(sheet)
    for col, (v, d) in enumerate(data.items()):
        for row, i in enumerate(indices + [-1]):
            x, y = col*480, row*206
            draw.text((x+6, y+4), f"{v}  step {d['step'][i]}  " + ("last query" if i == -1 else "head / left / right"),
                      fill="white")
            for j, rgb in enumerate(d["rgb"][i]):
                sheet.paste(Image.fromarray(rgb).resize((160, 120)), (x+160*j, y+22))
            for j, head in enumerate(WEIGHTS):
                gate = d["gate_" + head][i].mean(axis=0)
                draw.text((x+4+240*j, y+160), head + " gate", fill="white")
                grid = Image.fromarray((gate*255).astype("uint8")).resize((48, 56), Image.NEAREST)
                sheet.paste(grid, (x+86+240*j, y+145))
    sheet.save(path, quality=91)


def load_episode(folder, case, repeat, version, plan_id):
    meta = completed(folder, plan_id, case, repeat, version)
    require(meta is not None, f"Missing or damaged: {folder}")
    old = case["archive"][version]
    with np.load(folder / "trace.npz", allow_pickle=False) as stream:
        data = {k: stream[k] for k in stream.files}
    n = meta["controls"]
    require(0 < n <= old["step_limit"] and (meta["success"] or n == old["step_limit"])
            and meta["short_win"] == (meta["success"] and n <= case["cap_short"])
            and np.array_equal(data["step"], np.arange(0, n, 24))
            and len(data["drive"]) == n + 1 and bool(data["success"][-1]) == meta["success"], folder)
    return meta, data


def analyze(out, case, repeat, plan_id):
    task, seed, cap = case["task"], case["seed"], case["cap_short"]
    data, metrics, stability = {}, {}, {}
    for v in WEIGHTS:
        folder = location(out, case, repeat, v)
        meta, d = load_episode(folder, case, repeat, v, plan_id)
        data[v] = d
        old = case["archive"][v]
        expert = meta["expert"]
        metrics[v] = dict(short=meta["short_win"], raw=meta["success"], controls=meta["controls"],
                          raw_match=old["success"] == meta["success"], delta=meta["controls"] - old["controls"],
                          expert_exact=expert[-1]["solved"] and expert[-1]["scene"] == case["row"]["scene"],
                          attempts=len(expert), events=milestones(task, d, cap), queries=predictions(d))
        if repeat > 1:
            ref, a = load_episode(location(out, case, 1, v), case, 1, v, plan_id)
            stability[v] = dict(short_match=meta["short_win"] == ref["short_win"],
                                raw_match=meta["success"] == ref["success"],
                                delta=meta["controls"] - ref["controls"], **compare(a, d, cap))
    paired = compare(data["V2"], data["V3"], cap)
    for m in metrics.values():
        m["predicted_first"] = first_prediction(m["queries"], paired["through_step"])
    outcome = "".join(label(m["short"]) for m in metrics.values())
    report = dict(task=task, seed=seed, repeat=repeat, expected=case["paired_outcome_065"],
                  observed=outcome, metrics=metrics, stability=stability, **paired)
    write_json(folder.parent / "pair.json", report)
    save_sheet(folder.parent / "compare.jpg", data, paired["first"])
    return report


def summarize(out, plan, plan_id, repeats):
    reports, errors = [], []
    lines = ["===== BEGIN ROBOTWIN PHASE2 ====="]
    for rep in range(1, repeats + 1):
        pairs = []
        for case in plan["cases"]:
            try:
                pairs.append(analyze(out, case, rep, plan_id))
            except Exception as exc:
                traceback.print_exc()
                errors.append(f"r{rep} {case['task']}/{case['seed']} {exc}")
        reports.extend(pairs)
        count = Counter(p["observed"] for p in pairs)
        same = sum(p["expected"] == p["observed"] for p in pairs)
        init = sum(p["initial"]["match"] for p in pairs)
        exact = sum(all(m["expert_exact"] for m in p["metrics"].values()) for p in pairs)
        lines.append(f"r{rep} complete={len(pairs)}/24 65%={dict(count)} archive_pairs={same} "
                     f"strict_initial={init} exact_expert_pairs={exact}")
        for v in WEIGHTS:
            ms = [p["metrics"][v] for p in pairs]
            lines.append(f"{v} archive_raw_match={sum(m['raw_match'] for m in ms)}/{len(ms)} "
                         f"same_controls={sum(m['delta']==0 for m in ms)}")
            if rep > 1:
                rs = [p["stability"][v] for p in pairs]
                lines.append(f"{v} vs r1 n={len(rs)} initial={sum(r['initial']['match'] for r in rs)} "
                             f"65%_match={sum(r['short_match'] for r in rs)} raw_match={sum(r['raw_match'] for r in rs)} "
                             f"same_controls={sum(r['delta']==0 for r in rs)}")
                changed = [f"{p['task']}/{p['seed']}" for p, r in zip(pairs, rs)
                           if not r["short_match"] or not r["raw_match"]]
                if changed:
                    lines.append(f"{v} changed_outcome_vs_r1={changed}")
        replay = [p["same_input_action_max"] for p in pairs if p["same_input_action_max"] is not None]
        lines.append(f"identical_first_inputs={len(replay)} max_action_diff_same_head="
                     f"{max((max(x.values()) for x in replay), default=None)}")
        for outcome in ("WF", "FW", "WW"):
            group = [p for p in pairs if p["expected"] == p["observed"] == outcome
                     and p["initial"]["match"] and all(m["expert_exact"] for m in p["metrics"].values())]
            if not group:
                continue
            qs = [p["metrics"]["V2"]["queries"][0] for p in group]
            means = {k: np.round(np.mean([q[k] for q in qs], axis=0), 4).tolist()
                     for k in ("arm_mae", "grip_mae", "latent_mae", "gate_v2", "gate_v3")}
            lines.append(f"matched {outcome} n={len(qs)} first_query_mean {means}")
        lines.append("task seed old>new init=ok/RGB_MAE expert steps(delta) V2/V3 "
                     "pred0_armMAE,flips@V2obs pred(arm/grip)@V2:V3 actual(q/grip/tcp/obj) lift3cm/target V2:V3")
        for p in pairs:
            a, b = p["metrics"].values()
            m = p["initial"]
            init_tag = "ok" if m["match"] else f"check/{m['rgb_mae']:.3f}"
            q = a["queries"][0]
            div = "/".join(map(show, p["first"].values()))
            target = {"dump_bin_bigbin": "bin_high", "grab_roller": "roller_high"}.get(p["task"], "aligned")
            events = ":".join(f"{show(x['events']['lift3cm'])}/{show(x['events'][target])}" for x in (a, b))
            pred = ":".join(f"{show(x['arm_offset'])}/{show(x['grip_offset'])}"
                            for x in (a["predicted_first"], b["predicted_first"]))
            steps = "/".join(f"{x['controls']}({x['delta']:+})" for x in (a, b))
            expert = "ok" if a["expert_exact"] and b["expert_exact"] else "check"
            lines.append(f"{p['task']} {p['seed']} {p['expected']}>{p['observed']} {init_tag} {expert} "
                         f"{steps} {q['arm_mae']:.4f},{q['grip_flips']} {pred} {div} {events}")
    lines += ["ERROR " + e for e in errors]
    lines.extend([f"status={'INCOMPLETE' if errors else 'COMPLETE'} pairs={len(reports)}/{24*repeats}",
                  "===== END ROBOTWIN PHASE2 ====="])
    write_json(out / "summary.json", dict(plan_id=plan_id, repeats=repeats, errors=errors, pairs=reports))
    text = "\n".join(lines) + "\n"
    temp = out / "summary.txt.tmp"
    temp.write_text(text)
    temp.replace(out / "summary.txt")
    print(text, end="")
    return int(bool(errors))
