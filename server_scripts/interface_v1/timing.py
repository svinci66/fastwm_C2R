"""Isolated single-GPU end-to-end benchmark and a separate stage profiling pass."""
from contextlib import ExitStack
import csv
import hashlib
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from unittest.mock import patch

import numpy as np
import torch

from clean_pair.paired import read, seal, unseal
from deployment import EvaluationPolicy, as_obs
from kit_config import load_config
from model import InterfaceHead, encode_rgb, save_rgb
from panel import DOMAINS, NOISE, observation, collect, _weights
from report import CONTRASTS
from training.features import digest_object

WARMUP, N = 20, 200


def device():
    p = torch.cuda.get_device_properties(0)
    return dict(host=socket.gethostname(), name=p.name, uuid=str(p.uuid), torch=str(torch.__version__),
                precision="bf16", batch=1)


def compute_pids(identity):
    table = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid",
                                     "--format=csv,noheader,nounits"], text=True)
    uuid = identity["uuid"].removeprefix("GPU-").lower()
    if len(uuid) != 36:
        raise RuntimeError(f"Cannot verify GPU UUID: {identity}")
    return sorted(r.strip() for r in table.splitlines() if uuid in r.lower())


def starts(out, plan):
    # Interleave domains. Each sample is independently checked against the locked first frame.
    return [(d, t, i, *observation(out, plan, d, t, i)) for i in range(min(plan["size"], 2))
            for t in plan["tasks"] for d in DOMAINS]


def sample_id(rows):
    return digest_object([(d, t, i, hashlib.sha256(v.tobytes()).hexdigest(), state.tolist(), text)
                          for d, t, i, v, state, text in rows])


@torch.inference_mode()
def regression(out, plan):
    if plan["size"] != 1:
        raise ValueError("Regression requires the separate development smoke panel")
    rows = starts(out, plan)
    record = {}
    with EvaluationPolicy(load_config(), out, plan, ["N", "A"], [r[-1] for r in rows], timing=True) as p:
        for d, t, i, v, state, text in rows:
            actual = p.regression(v, state, text)
            expected = {r["arm"]: r["first_chunk_sha256"] for r in collect(out, plan, d, t, 1, ["N", "A"])}
            if expected != actual or not p.qwen.metrics["synchronized"]:
                raise ValueError(f"First actions changed between the closed loop and replay: {d}")
            record[d] = actual
        # No fitting or checkpoint selection. Exercise all trainable paths on one held-out
        # Clean input with disposable weights, including the one-call RGB -> Wan bridge.
        _, _, _, v, state, text = rows[0]
        for arm in ("L", "Rz", "Rp"):
            torch.manual_seed(17)
            p.heads[arm] = InterfaceHead(arm).to(p.device).eval().requires_grad_(False)
            z, a = p.query(v, state, text, arm)
            if not np.isfinite(a).all() or a.shape != (32, 14):
                raise ValueError("Invalid smoke action")
            if arm != "L":
                if not torch.equal(z, encode_rgb(p.policy.model.vae, p.rgb)):
                    raise ValueError("Deployed RGB differs from the differentiable bridge")
                save_rgb(out / f"{arm}_untrained.png", p.rgb)
            record[arm + "_untrained"] = hashlib.sha256(a.tobytes()).hexdigest()
        if record["Rz_untrained"] != record["Rp_untrained"]:
            raise ValueError("Identically initialized RGB deployment paths differ")
        record["profile_example"] = measure(p, "A", rows[0], True)
        record["profile_native_example"] = measure(p, "N", rows[0], True)
    seal(out / "regression.json", dict(plan=digest_object(plan), hashes=record))
    print("[interface] Native, A and untrained L/Rz/Rp regression passed", record)


def stamp():
    torch.cuda.synchronize()
    return time.perf_counter()


def measure(p, arm, sample, profile=False):
    d, t, i, views, state, text = sample
    p.policy.reset()
    p.timing = profile
    marks = {}
    with ExitStack() as stack:
        if profile:
            # Profile only nonvisual boundaries. N always retains the released image encoder.
            def boundary(obj, attr, label, after=False):
                original = getattr(obj, attr)

                def call(*args, **kwargs):
                    if not after:
                        marks[label] = stamp()
                    result = original(*args, **kwargs)
                    if after:
                        marks[label] = stamp()
                    return result
                stack.enter_context(patch.object(obj, attr, call))
            boundary(p.policy, "_normalize_state", "prep", True)
            boundary(p.policy.model, "encode_prompt", "vision")
            boundary(p.policy.model.infer_action_scheduler, "build_inference_schedule", "context")
            boundary(p.policy, "_denormalize_action", "denoise")
        began = stamp()
        actions = p.actions(arm, as_obs(views, state), views, state, text)
        end = stamp()
    if p.noise_sha256 != NOISE or (arm != "N" and not p.qwen.metrics.get("synchronized")):
        raise ValueError("Noise or Qwen synchronization changed")
    result = dict(domain=d, task=t, episode=i, e2e_ms=(end - began) * 1000,
                  action_sha256=hashlib.sha256(actions.tobytes()).hexdigest())
    if profile:
        previous = began
        for key in ("prep", "vision", "context", "denoise", "return"):
            now = end if key == "return" else marks[key]
            result[key + "_ms"] = (now - previous) * 1000
            previous = now
        result.update(p.stages)
    return result


def percentiles(records):
    return {key: dict(zip(("p50", "p95"), np.percentile([x[key] for x in records], [50, 95]).tolist()))
            for key in records[0] if key.endswith("_ms")}


def benchmark(out, plan, arm, folder):
    if plan["size"] != 20 or torch.cuda.device_count() != 1:
        raise ValueError("Use one exclusive device with the formal registered panel")
    rows = starts(out, plan)
    if len(rows) != N:
        raise ValueError("Missing timing inputs")
    hardware = device()
    # CUDA may start a context while querying properties. nvidia-smi may report
    # host PIDs rather than container PIDs. Require exactly our own context first.
    torch.empty(1, device="cuda:0")
    torch.cuda.synchronize()
    seen = compute_pids(hardware)
    if len(seen) != 1:
        raise RuntimeError(f"Expected a single visible CUDA context before timing: {seen}")
    with EvaluationPolicy(load_config(), out, plan, [arm], [r[-1] for r in rows], timing=True) as policy:
        if (arm == "N") != (policy.qwen is None and not policy.heads):
            raise ValueError("Incorrect model isolation")
        for row in rows[:WARMUP]:
            measure(policy, arm, row)
        active = compute_pids(hardware)
        if seen[0] not in active or len(active) != (1 if arm == "N" else 2):
            raise RuntimeError(f"Cannot verify main and Qwen processes during timing: {active}")
        torch.cuda.reset_peak_memory_stats()
        raw = [measure(policy, arm, row) for row in rows]
        main = torch.cuda.max_memory_allocated()
        qwen = 0 if arm == "N" else policy.qwen.metrics["peak_allocated_bytes"]
        if compute_pids(hardware) != active:
            raise RuntimeError("GPU processes changed during timing")
        # Independent profiling pass. Per-stage fences never enter the 200 primary samples.
        stages = [measure(policy, arm, row, True) for row in rows]
        if compute_pids(hardware) != active:
            raise RuntimeError("GPU processes changed during profiling")
        if any(a["action_sha256"] != b["action_sha256"] for a, b in zip(raw, stages, strict=True)):
            raise ValueError("Profiling altered actions")
        if arm in ("Rz", "Rp"):
            save_rgb(folder / f"{arm}_last.png", policy.rgb)
        result = dict(arm=arm, plan=digest_object(plan), weight=_weights(out, plan, [arm])[arm],
                      hardware=hardware, observations=sample_id(rows), warmup=WARMUP, n=N, processes=active,
                      main_peak_bytes=main, qwen_peak_bytes=qwen, sum_peak_bytes=main+qwen,
                      e2e=percentiles(raw)["e2e_ms"], stages=percentiles(stages), raw=raw, profiles=stages)
        seal(folder / f"{arm}.json", result)
        print("[timing]", arm, result["e2e"], "ms", main+qwen, "bytes")


def table(out, plan, folder, arms):
    records = [unseal(folder / f"{arm}.json") for arm in arms]
    expected = sample_id(starts(out, plan))
    weights = _weights(out, plan, arms)
    result = []
    for arm, r in zip(arms, records, strict=True):
        if (r["arm"] != arm or r["hardware"] != records[0]["hardware"] or r["weight"] != weights[arm]
                or r["observations"] != expected or r["plan"] != digest_object(plan)
                or r["warmup"] != WARMUP or len(r["raw"]) != r["n"] or r["n"] != N
                or len(r["profiles"]) != N or r["e2e"] != percentiles(r["raw"])["e2e_ms"]
                or r["stages"] != percentiles(r["profiles"])
                or r["sum_peak_bytes"] != r["main_peak_bytes"] + r["qwen_peak_bytes"]
                or r["main_peak_bytes"] <= 0 or (r["qwen_peak_bytes"] > 0) != (arm != "N")):
            raise ValueError(f"Timing conditions changed for {arm}")
        item = dict(arm=arm, n=N, p50_ms=r["e2e"]["p50"], p95_ms=r["e2e"]["p95"],
                    main_peak_bytes=r["main_peak_bytes"], qwen_peak_bytes=r["qwen_peak_bytes"],
                    sum_peak_bytes=r["sum_peak_bytes"])
        for k, values in r["stages"].items():
            for key, value in values.items():
                item[f"profile_{k}_{key}"] = value
        result.append(item)
    with (folder / "timing.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in result for k in row)))
        writer.writeheader()
        writer.writerows(result)
    by_arm = {row["arm"]: row for row in result}
    lines = ["# 独占单卡重规划耗时", "",
             "各分支独立加载，固定同一批 200 个首帧观测。预热 20 次后分别计算端到端耗时分位数。"
             "另用 200 次查询记录分段耗时，含分段同步开销，不能与端到端分位数直接相加。", "",
             "|分支|P50 毫秒|P95 毫秒|两进程峰值之和 GiB|", "|---|---:|---:|---:|"]
    for row in result:
        lines.append(f'|{row["arm"]}|{row["p50_ms"]:.2f}|{row["p95_ms"]:.2f}|{row["sum_peak_bytes"]/2**30:.3f}|')
    lines += ["", "下表按左侧分位数减右侧分位数计算。负值表示左侧更快。", "",
              "|比较|ΔP50 毫秒|ΔP95 毫秒|", "|---|---:|---:|"]
    for x, y in CONTRASTS:
        if x in by_arm and y in by_arm:
            diffs = [by_arm[x][k] - by_arm[y][k] for k in ("p50_ms", "p95_ms")]
            lines.append(f"|{x} − {y}|{diffs[0]:+.2f}|{diffs[1]:+.2f}|")
    lines += ["", "峰值为主进程与 Qwen 子进程各自的 PyTorch 已分配显存峰值之和，"
              "可能发生在不同时间。N 仅含主进程。各臂共用预编码的动作侧语言缓存。"
              "闭环成功率需另看配对报告。"]
    (folder / "timing.md").write_text("\n".join(lines) + "\n")
    return result


if __name__ == "__main__":
    root = Path(sys.argv[1])
    plan = read(root / "plan.json")
    if sys.argv[2] == "regression":
        regression(root, plan)
    else:
        benchmark(root, plan, sys.argv[2], Path(sys.argv[3]))
