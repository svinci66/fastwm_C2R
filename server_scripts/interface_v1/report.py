"""Paired contrasts on already validated panel.collect rows. No cross-run imports."""
from collections import Counter
import csv
from hashlib import sha256
from io import StringIO
import json
import math
from pathlib import Path
import tempfile

import numpy as np

if __package__:
    from .estimates import budget
else:
    from estimates import budget

DOMAINS = ("random", "clean")
SPLITS = ("seen", "unseen")
UNSEEN = {"place_a2b_left", "place_a2b_right", "place_object_scale", "place_object_stand"}
CONTRASTS = (("A", "N"), ("L", "Rz"), ("Rz", "Rp"), ("L", "Rp"))
DRAWS, SEED = 20_000, 20261230
SENSITIVITY_PP = (1, 2, 5)
IDENTITY = ("domain", "task", "episode", "seed", "instruction", "step_limit", "initial_sha256")


def _csv(rows):
    stream = StringIO(newline="")
    fields = dict.fromkeys(k for row in rows for k in row)
    w = csv.DictWriter(stream, fieldnames=list(fields), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return stream.getvalue()


def _save(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        stream.write(content)
    Path(stream.name).replace(path)


def _index(plan, count, arms, rows):
    tasks = set(plan["tasks"])
    if plan["size"] == 1:   # Local integration test
        if count != 1 or not tasks:
            raise ValueError("Smoke tests require exactly one seed per task")
    elif (plan["size"] != 20 or count not in (8, 20) or len(tasks) != 50
          or len(plan["trained"]) != 46 or set(plan["trained"]) != tasks - UNSEEN):
        raise ValueError("Expected the fixed 46/4 training split and 8 or 20 seeds per task")
    if len(tasks) != len(plan["tasks"]):
        raise ValueError("Duplicate tasks in plan")

    index = {}
    for r in rows:
        d, t, i, arm = r["domain"], r["task"], r["episode"], r["arm"]
        key = d, t, i, arm
        if (key in index or arm not in arms or d not in DOMAINS or t not in tasks
                or type(i) is not int or i not in range(count)
                or not r["instruction"].strip() or r["step_limit"] != plan["limits"][t]
                or type(r["seed"]) is not int or r["seed"] < 730000):
            raise ValueError(f"Unknown, duplicate or invalid episode {key}")
        if r["status"] == "ok":
            if (type(r["success"]) is not bool or type(r["controls"]) is not int
                    or not 1 <= r["controls"] <= r["step_limit"]
                    or (not r["success"] and r["controls"] != r["step_limit"])
                    or r["chunks"] != (r["controls"] + 23) // 24 or not r["noise_sha256"]):
                raise ValueError(f"Invalid policy verdict {key}")
        elif (r["status"] not in ("missing", "pending") or r["success"] is not None
              or (r["status"] == "missing" and not r["reason"])):
            raise ValueError(f"Invalid missing verdict {key}")
        index[key] = r

    if len(index) != len(tasks) * len(DOMAINS) * count * len(arms):
        raise ValueError("Incomplete panel, every scheduled rollout needs an explicit status")
    for d in DOMAINS:
        for t in tasks:
            prev_seed = -1
            for i in range(count):
                batch = [index[d, t, i, a] for a in arms]
                first = batch[0]
                if (not first["initial_sha256"] or first["seed"] <= prev_seed
                        or any(r[k] != first[k] for r in batch for k in IDENTITY)
                        or len({r["noise_sha256"] for r in batch if r["status"] == "ok"}) > 1):
                    raise ValueError(f"Unmatched scene, instruction, seed or noise in {d}/{t}/{i}")
                prev_seed = first["seed"]
    return index


def _pair(lhs, rhs, split):
    # Always interpret X-Y as the change when replacing Y by X.
    row = {k: lhs[k] for k in IDENTITY}
    status = "ok"
    if lhs["status"] != "ok" or rhs["status"] != "ok":
        status = "missing" if "missing" in (lhs["status"], rhs["status"]) else "pending"
    x, y = lhs["success"], rhs["success"]
    outcome = (("both_fail", "gained"), ("lost", "retained"))[y][x] if status == "ok" else status
    return dict(**row, split=split, comparison=lhs["arm"] + "-" + rhs["arm"],
                lhs=x, rhs=y, lhs_status=lhs["status"], rhs_status=rhs["status"],
                lhs_reason=lhs["reason"], rhs_reason=rhs["reason"], outcome=outcome)


def _counts(pairs):
    c = Counter(p["outcome"] for p in pairs)
    n = len(pairs) - c["missing"] - c["pending"]
    x = sum(p["lhs"] for p in pairs if p["lhs"] is not None and p["rhs"] is not None)
    y = sum(p["rhs"] for p in pairs if p["lhs"] is not None and p["rhs"] is not None)
    if (x - y != c["gained"] - c["lost"] or y != c["retained"] + c["lost"]
            or n != x + c["lost"] + c["both_fail"]):
        raise ValueError("Inconsistent paired counts")
    return dict(expected=len(pairs), paired=n, missing=c["missing"], pending=c["pending"],
                lhs_success=x, rhs_success=y, retained=c["retained"], gained=c["gained"],
                lost=c["lost"], both_fail=c["both_fail"], net=x-y,
                loss_rate=c["lost"]/y if y else None,
                delta_pp=100*(x-y)/n if n == len(pairs) else None)


def _aggregate(groups, infer):
    """No formal estimate from an incomplete panel. Expose counts on available pairs."""
    s = _counts([p for group in groups for p in group])
    s.update(tasks=len(groups), ci95_pp=None, sensitivity_pp=None)
    if s["paired"] != s["expected"]:
        return s
    # Resample entire paired tasks, not individual rollouts. Every task has
    # the same denominator under the locked protocol.
    net = [_counts(g)["net"] for g in groups]
    if len({len(g) for g in groups}) != 1 or sum(net) != s["net"]:
        raise ValueError("Task weights do not match episode counts")
    if infer:
        draws = np.random.default_rng(SEED).choice(net, (DRAWS, len(groups))).sum(axis=1)
        lo, hi = np.percentile(100 * draws / s["paired"], [2.5, 97.5]).tolist()
        s["ci95_pp"] = [lo, hi]
        s["sensitivity_pp"] = {str(m): dict(lower_above_minus_margin=lo > -m,
                                             lower_above_plus_margin=lo > m,
                                             upper_below_minus_margin=hi < -m)
                               for m in SENSITIVITY_PP}
    return s


def _describe(label, s):
    n = s["paired"]
    loss = "无定义" if s["loss_rate"] is None else f'{s["loss_rate"]:.2%}'
    sentence = (f'- {label}配对覆盖 {n}/{s["expected"]}，缺失 {s["missing"]}，待评 {s["pending"]}。'
                f'在有效配对中，左、右各成功 {s["lhs_success"]}、{s["rhs_success"]} 次，'
                f'共同成功 {s["retained"]}，新增 {s["gained"]}，丢失 {s["lost"]}，共同失败 {s["both_fail"]}。'
                f'右侧成功的丢失比例为 {loss}。')
    if s["delta_pp"] is None:
        return sentence + "配对不全，暂不发布该组差值或区间。"
    sentence += f'任务等权差 {s["delta_pp"]:+.2f} 个百分点。'
    if s["ci95_pp"] is not None:
        lo, hi = s["ci95_pp"]
        sentence += f'95% 区间为 [{lo:+.2f}, {hi:+.2f}]。'
    return sentence


def _text(data):
    count = data["episodes_per_task"]
    title = {1: "本机冒烟检查，仅验证流程", 8: "前 8 个初态预览，禁止用于选模", 20: "每任务 20 个初态"}[count]
    lines = [f"# 双域配对 · {title}", "",
             "差值均为左侧减右侧。新增指右侧失败转为左侧成功，丢失反之。"
             "下文按有效配对计数，详细缺失原因见 episodes.csv 和 pairs.csv。", ""]
    if count != 1:
        lines.extend(["每域单独计算。每个任务等权，按任务整体配对重采样 20,000 次，95% 区间不包括独立重训波动。"
                      "分组依据为对齐头训练集，指令均为 unseen。未预设实际差异或 Clean 非劣界值，"
                      "1、2、5 个百分点仅作敏感性分析，不作非劣判定。", ""])
    for d, domain in data["domains"].items():
        lines += [f"## {d.title()}", ""]
        for arm, c in domain["coverage"].items():
            lines.append(f'- {arm} 有效 {c["ok"]}/{c["expected"]}，缺失 {c["missing"]}，待评 {c["pending"]}。')
            for why, n in c["reasons"].items():
                lines.append(f"  - {why} × {n}")
        for key, comparison in domain["comparisons"].items():
            label = key.replace("-", " − ")
            if comparison["primary"]:
                label += "（主比较）"
            s = comparison["overall"]
            lines += ["", f"### {label}", "", _describe("全部任务", s)]
            if s["ci95_pp"] is not None:
                lo, hi = s["ci95_pp"]
                lines += ["  - 敏感性分析（百分点） " + "，".join(
                    f"阈值 ±{m} 时，区间下限距 −{m} 为 {lo+m:+.2f}、距 +{m} 为 {lo-m:+.2f}"
                    for m in SENSITIVITY_PP) + "。"]
            for split, group in comparison["splits"].items():
                lines.append(_describe("已见 46 项" if split == "seen" else "未见 4 项（仅描述）", group))
        lines.append("")
    if "L" in data["arms"]:
        lines.append("L − Rz 比较相同潜变量监督下的两条路径，RGB 分支另含解码器和 VAE 计算。"
                     "Rz − Rp 在 RGB 路径内改变监督。L − Rp 同时改变两者，单独领先无法归因于接口。"
                     "一次训练只支持本配置的比较，单次重规划时延另报。")
    else:
        lines.append("A − N 单独检验接入原版 V3 A 的变化。净差接近零时也要查看新增和丢失。")
    return "\n".join(lines) + "\n"

def _check_snapshot(file, current):
    if not file.is_file():
        return
    with file.open(encoding="utf-8", newline="") as stream:
        prior = list(csv.DictReader(stream))
    now = list(csv.DictReader(StringIO(current, newline="")))
    if len(prior) != len(now):
        raise ValueError(f"Prior report count changed: {file}")
    for a, b in zip(prior, now):
        if (any(a[k] != b[k] for k in (*IDENTITY, "arm", "split"))
                or (a["status"] != "pending" and a != b)):
            raise ValueError(f"Prior panel or terminal episode changed: {file}")


def summarize(out, plan, count, arms, rows):
    """One evaluation group, both domains. Never pool the 8 and 20 episode reports."""
    armset = set(arms)
    if armset == {"A", "N"}:
        tag = "NA"
    elif armset in ({"L", "Rz", "Rp"}, {"L", "Rz"}):
        tag = "RGB"
    elif count == 1 and armset == {"A", "N", "L", "Rz", "Rp"}:
        tag = "smoke"
    else:
        raise ValueError(f"Unexpected reporting group {arms}")
    if len(arms) != len(armset):
        raise ValueError("Duplicate branches")
    index = _index(plan, count, arms, rows)
    tasks = sorted(plan["tasks"])
    splits = {t: "seen" if t in plan["trained"] else "unseen" for t in tasks}
    directory = Path(out) / "reports" / f"{tag}_n{count}"
    episodes = [dict(index[k], split=splits[k[1]]) for k in sorted(index)]
    csv_text = _csv(episodes)
    _check_snapshot(directory / "episodes.csv", csv_text)
    if count == 20:
        _check_snapshot(directory.parent / f"{tag}_n8/episodes.csv",
                        _csv([r for r in episodes if r["episode"] < 8]))
    data = dict(arms=list(arms), episodes_per_task=count, preview=count == 8, smoke=count == 1,
                bootstrap_unit="task", draws=DRAWS, rng_seed=SEED, noninferiority_margin_pp=None,
                meaningful_margin_pp=None, diagnostic_thresholds_pp=list(SENSITIVITY_PP),
                plan_sha256=sha256(json.dumps(plan, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
                episodes_sha256=sha256(csv_text.encode()).hexdigest(), domains={})
    by_task, by_pair = [], []
    for d in DOMAINS:
        section = data["domains"][d] = dict(coverage={}, comparisons={})
        for arm in arms:
            rset = [r for r in episodes if r["domain"] == d and r["arm"] == arm]
            c = Counter(r["status"] for r in rset)
            reasons = Counter(r["reason"] or r["status"] for r in rset if r["status"] != "ok")
            section["coverage"][arm] = dict(expected=len(rset), ok=c["ok"], missing=c["missing"],
                                             pending=c["pending"], reasons=dict(reasons))
        for x, y in CONTRASTS:
            if x not in armset or y not in armset:
                continue
            key = x + "-" + y
            groups = {}
            for t in tasks:
                pairs = groups[t] = [_pair(index[d, t, i, x], index[d, t, i, y], splits[t])
                                     for i in range(count)]
                by_pair.extend(pairs)
                by_task.append(dict(domain=d, comparison=key, task=t, split=splits[t], **_counts(pairs)))
            overall = _aggregate(list(groups.values()), count != 1)
            section["comparisons"][key] = dict(
                primary=(d == "random" and key == "L-Rz"), lhs=x, rhs=y, overall=overall,
                splits={} if count == 1 else {
                    name: _aggregate([group for t, group in groups.items() if splits[t] == name],
                                     name == "seen") for name in SPLITS})
            print(f"[report] {d} {key} coverage {overall['paired']}/{overall['expected']}"
                  f" missing={overall['missing']} pending={overall['pending']}", flush=True)
    _save(directory / "episodes.csv", csv_text)
    _save(directory / "pairs.csv", _csv(by_pair))
    _save(directory / "tasks.csv", _csv(by_task))
    _save(directory / "conclusions.md", _text(data))
    _save(directory / "summary.json", json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    return data
