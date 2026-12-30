"""Measured stage accounting and conditional eight-GPU projections. See INTERFACE_BUDGET.md."""
from collections import defaultdict
import json
import math
from pathlib import Path
import tempfile

# Audit 2026-12-24, 8 x H20, three workers per device. These are durations
# between log events, not measurements of this experiment.
TRAIN = ("L", "Rz", "Rp")
STEPS = 10_350
GEO_TRAIN_SECONDS = 6049
GEO_EVAL_SECONDS = {8: 4291, 20: 5978}
EPISODES = {"NA8": 1600, "NA20": 2400, "RGB8": 2400, "RGB20": 3600}
TIME = ("time_N", "time_A", "time_L", "time_Rz", "time_Rp")


def _read_stages(out):
    stages = defaultdict(lambda: dict(seconds=0., gpu_hours=0., attempts=0, completed=False))
    log = out / "stages.jsonl"
    if log.is_file():
        for line in log.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if (type(r["gpus"]) is not int or not 0 <= r["gpus"] <= 8 or type(r["completed"]) is not bool
                    or not math.isfinite(r["seconds"]) or r["seconds"] < 0):
                raise ValueError(f"Invalid stage accounting: {r}")
            s = stages[r["stage"]]
            s["seconds"] += r["seconds"]
            s["gpu_hours"] += r["seconds"] * r["gpus"] / 3600
            s["completed"] |= r["completed"]
            s["attempts"] += 1
    return dict(stages)


def _forecast(out, plan, measured):
    workers = int(plan.get("workers_per_gpu", 2))
    if workers < 1:
        raise ValueError("workers_per_gpu must be positive")
    done = {k: s["seconds"] for k, s in measured.items() if s["completed"] and s["seconds"] > 0}
    forecast = {}
    for arm in TRAIN:
        if arm in done:
            continue
        progress = out / "training" / arm / "progress.json"
        seconds, source = done.get("L", GEO_TRAIN_SECONDS), "本轮 L" if "L" in done else "历史 Geo1"
        steps = STEPS
        if progress.exists():
            r = json.loads(progress.read_text())
            if (r["arm"] != arm or r["steps"] != STEPS or not 0 <= r["step"] <= STEPS
                    or not 0 <= r["session_steps"] <= r["step"] or not math.isfinite(r["elapsed_seconds"])
                    or r["elapsed_seconds"] < 0):
                raise ValueError(f"Invalid progress: {progress}")
            steps -= r["step"]
            seconds *= steps/STEPS
            if r["session_steps"] > 0:
                seconds = steps * r["elapsed_seconds"] / r["session_steps"]
                source = f'本轮 {arm} 当前片段 {r["session_steps"]} 步'
        forecast[arm] = dict(seconds=seconds, gpus=8, source=source, remaining_steps=steps)

    def reference(stage):
        n = 8 if stage.endswith("8") else 20
        return GEO_EVAL_SECONDS[n] * EPISODES[stage] / (400 if n == 8 else 600)

    for k, n in EPISODES.items():
        if k in done:
            continue
        # Transfer measured throughput to the supplementary 12 via the historical
        # ratio, retaining differences in task setup overhead between phases.
        candidates = ["RGB8", "NA20", "NA8"] if k.startswith("RGB") else ["NA8", "NA20"]
        prior = next((name for name in candidates if name in done), None)
        if prior:
            ratio = done[prior] / reference(prior)
            source = f"本轮 {prior} 按阶段折算"
        else:
            ratio = 3 / workers
            source = f"历史 Geo1 × 3/{workers}"
        forecast[k] = dict(seconds=reference(k) * ratio, gpus=8, source=source, planned_rollouts=n)
    for stage in TIME:
        if stage in done:
            continue
        # N excludes Qwen and is unsuitable as a proxy for the adapted arms.
        if stage != "time_N" and "time_A" in done:
            forecast[stage] = dict(seconds=done["time_A"], gpus=1, source="本轮 A 计时阶段")
    return forecast


def _table(data):
    lines = ["# 运行用时和条件外推", "",
             "## 已记录阶段", "",
             "|阶段|记录次数|至少一次正常退出|累计小时|GPU 小时|",
             "|---|---:|---:|---:|---:|"]
    for k, s in data["measured"].items():
        lines.append(f'|{k}|{s["attempts"]}|{"是" if s["completed"] else "否"}|{s["seconds"]/3600:.3f}|{s["gpu_hours"]:.3f}|')
    lines += ["", f'累计 {data["recorded_hours"]:.3f} 小时，{data["recorded_gpu_hours"]:.3f} GPU 小时。'
              "按阶段日志累计，包括已记录的中断和重试。退出状态不能代替配对覆盖率。", "",
              "## 尚未完成的阶段", "",
              "|阶段|依据|估计小时|估计 GPU 小时|", "|---|---|---:|---:|"]
    for k, s in data["projected"].items():
        lines.append(f'|{k}|{s["source"]}|{s["seconds"]/3600:.3f}|{s["seconds"]*s["gpus"]/3600:.3f}|')
    lines += ["", f'可外推部分还需约 {data["projected_hours"]:.2f} 小时，'
              f'{data["projected_gpu_hours"]:.2f} GPU 小时。'
              "单卡计时按实际用卡数计算，整机预留费用可能更高。", "",
              "暂无估计的阶段包括 " + ("、".join(data["unknown"]) or "无") + "。"
              "预检、筛选、额外复位、启动与重试只在记录后计入。"
              "中途评测按整段估计，训练按最近进度估计，未计入运行中尚未落盘的耗时。"
              "不能将投影直接视为总时限或剩余算力配额。"]
    return "\n".join(lines) + "\n"


def budget(out, plan):
    out = Path(out)
    measured = _read_stages(out)
    smoke = plan["size"] == 1
    projected = {} if smoke else _forecast(out, plan, measured)
    unknown = [] if smoke else [k for k in ("panel", *TIME)
                                if not measured.get(k, {}).get("completed") and k not in projected]
    data = dict(smoke=smoke, measured=measured, projected=projected, unknown=unknown,
                recorded_hours=sum(s["seconds"] for s in measured.values())/3600,
                recorded_gpu_hours=sum(s["gpu_hours"] for s in measured.values()),
                projected_hours=sum(s["seconds"] for s in projected.values())/3600,
                projected_gpu_hours=sum(s["seconds"] * s["gpus"] for s in projected.values())/3600)
    out.mkdir(parents=True, exist_ok=True)
    for name, content in (("budget.md", _table(data)),
                          ("budget.json", json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)+"\n")):
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=out, delete=False) as f:
            f.write(content)
        Path(f.name).replace(out / name)
    return data
