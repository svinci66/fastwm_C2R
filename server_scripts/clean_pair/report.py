"""Paired Clean retention report. The caller verifies the two simulator resets."""
import csv
from io import StringIO
import json
from math import comb
from pathlib import Path

import numpy as np


UNSEEN = frozenset({"place_a2b_left", "place_a2b_right", "place_object_scale", "place_object_stand"})
DRAWS, RNG_SEED = 20_000, 20261228
PREVIEW, FULL = "native_vs_v3_preview_8", "native_vs_v3"


def _validate(rows, count):
    if count not in (8, 20) or len(rows) != 50 * count:
        raise ValueError("Expected exactly 50 tasks x 8 or 20 matched Clean episodes")
    groups = {}
    for row in rows:
        for key in ("task", "instruction", "initial_sha256"):
            if not isinstance(row.get(key), str) or not row[key].strip():
                raise ValueError(f"Missing {key}")
        for key in ("episode", "seed", "native_steps", "v3_steps", "step_limit"):
            if type(row.get(key)) is not int:
                raise ValueError(f"Invalid {key}")
        for policy in ("native", "v3"):
            if type(row.get(policy)) is not bool or not 0 < row[policy + "_steps"] <= row["step_limit"]:
                raise ValueError(f"Invalid {policy} result")
        groups.setdefault(row["task"], []).append(row)
    if len(groups) != 50 or not UNSEEN.issubset(groups):
        raise ValueError("Expected 46 alignment training tasks and four held-out tasks")
    for task, group in groups.items():
        group.sort(key=lambda r: r["episode"])
        if ([r["episode"] for r in group] != list(range(count))
                or len({r["seed"] for r in group}) != count
                or len({r["step_limit"] for r in group}) != 1):
            raise ValueError(f"Missing or duplicate episode/seed or inconsistent step limit for {task}")
    return {t: groups[t] for t in sorted(groups)}


def _metrics(rows):
    total = len(rows)
    native = sum(r["native"] for r in rows)
    v3 = sum(r["v3"] for r in rows)
    retained = sum(r["native"] and r["v3"] for r in rows)
    lost, gained = native - retained, v3 - retained
    n = lost + gained
    tail = sum(comb(n, k) for k in range(min(lost, gained) + 1))
    return dict(episodes=total, native_success=native, v3_success=v3,
                native_rate=native / total, v3_rate=v3 / total,
                retained=retained, lost=lost, gained=gained, both_fail=total - retained - n,
                net=gained - lost, delta_percentage_points=100 * (gained - lost) / total,
                retention_rate=retained / native if native else None,
                loss_rate=lost / native if native else None,
                mcnemar_exact_two_sided=min(1., 2 * tail / 2**n))


def _aggregate(groups, tasks):
    stats = _metrics([row for t in groups for row in groups[t]])
    # Every task contributes the same number of pairs. Resample whole tasks.
    net = [tasks[t]["net"] for t in groups]
    draws = np.random.default_rng(RNG_SEED).choice(net, (DRAWS, len(net))).sum(axis=1)
    stats["task_bootstrap_delta_pp_95"] = np.percentile(100 * draws / stats["episodes"], [2.5, 97.5]).tolist()
    stats["task_count"] = len(net)
    return stats


def _csv(rows):
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def _save(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def _show(label, s):
    n = s["episodes"]
    lo, hi = s["task_bootstrap_delta_pp_95"]
    rates = (f'保留率 {s["retention_rate"]:.2%}，损失率 {s["loss_rate"]:.2%}' if s["native_success"]
             else "原生成功数为零，保留率和损失率无定义")
    print(f'【{label} · {s["task_count"]} 项】原生 {s["native_success"]}/{n} ({s["native_rate"]:.2%})，'
          f'V3 {s["v3_success"]}/{n} ({s["v3_rate"]:.2%})，V3 − 原生 {s["delta_percentage_points"]:+.2f} pp\n'
          f'  保留 {s["retained"]}，丢失 {s["lost"]}，新增 {s["gained"]}，共同失败 {s["both_fail"]}。{rates}\n'
          f'  按任务配对重采样 95% CI [{lo:+.2f}, {hi:+.2f}] pp，双侧精确 McNemar p={s["mcnemar_exact_two_sided"]:.6e}')


def write_report(out: Path, rows: list[dict], count: int) -> None:
    groups = _validate(rows, count)
    tasks, pairs = {}, []
    for task, group in groups.items():
        split = "unseen" if task in UNSEEN else "seen"
        tasks[task] = dict(split=split, **_metrics(group))
        for r in group:
            outcome = (("both_fail", "gained"), ("lost", "retained"))[r["native"]][r["v3"]]
            pairs.append(dict(task=task, split=split, episode=r["episode"], seed=r["seed"],
                              instruction=r["instruction"], native=int(r["native"]), v3=int(r["v3"]),
                              outcome=outcome, native_steps=r["native_steps"], v3_steps=r["v3_steps"],
                              step_limit=r["step_limit"], initial_sha256=r["initial_sha256"]))
    stem = PREVIEW if count == 8 else FULL
    preview = out / f"{PREVIEW}_pairs.csv"
    if count == 20 and preview.exists() and preview.read_bytes() != _csv([r for r in pairs if r["episode"] < 8]):
        raise ValueError("Clean results differ from the previously reported eight-episode prefix")
    splits = {s: _aggregate({t: g for t, g in groups.items() if tasks[t]["split"] == s}, tasks)
              for s in ("seen", "unseen")}
    overall = _aggregate(groups, tasks)
    report = dict(domain="clean", instruction_type="unseen", episodes_per_task=count, preview=count == 8,
                  split_reference="V3 alignment head training tasks", delta="V3 - native",
                  bootstrap_draws=DRAWS, bootstrap_seed=RNG_SEED,
                  overall=overall, splits=splits, tasks=tasks)
    out.mkdir(parents=True, exist_ok=True)
    _save(out / f"{stem}_pairs.csv", _csv(pairs))
    _save(out / f"{stem}_tasks.csv", _csv([dict(task=t, **s) for t, s in tasks.items()]))
    _save(out / f"{stem}.json", (json.dumps(report, indent=2, allow_nan=False) + "\n").encode())
    print(f"[Clean] {'预览' if count == 8 else '完整结果'} {out / stem}.json")
    _show("全部任务", overall)
    _show("对齐头已见", splits["seen"])
    _show("对齐头未见", splits["unseen"])
