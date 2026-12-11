#!/usr/bin/env python3
"""Verify batched Qwen3-VL forward matches single-sample forward and measure speedup."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time

import torch

KIT_DIR = Path(__file__).resolve().parents[1] / "vlm_wam_50task_kit"
sys.path.insert(0, str(KIT_DIR))

from data_tools.frames import load_sample, records  # noqa: E402
from kit_config import load_config  # noqa: E402
from policy.qwen_process import QwenProcess  # noqa: E402


def main() -> int:
    cfg = load_config(os.environ.get("VLM_WAM_CONFIG"))
    bsz = max(2, int(os.environ.get("VLM_WAM_QWEN_BATCH", "8")))
    prep = KIT_DIR / "data_prepared"
    rows = records(prep, split="train")
    # Pick bsz samples across distinct tasks/prompt lengths
    stride = max(1, len(rows) // bsz)
    chosen = [rows[(i * stride) % len(rows)] for i in range(bsz)]
    items = []
    for i, row in enumerate(chosen):
        s = load_sample(prep, row, variant=i % 4)
        items.append((s["views"], s["instruction"]))

    dual_shallow = os.environ.get("VLM_WAM_DUAL_SHALLOW", "0") == "1"
    shallow_blocks = (5, 2) if dual_shallow else (5,)

    with QwenProcess(cfg["runtime"]["qwen_python"], cfg["paths"]["qwen_dir"], "cuda:0",
                     shallow_blocks=shallow_blocks) as qp:
        # Warmup once
        _ = qp(*items[0])
        torch.cuda.synchronize()

        t0 = time.monotonic()
        singles = [qp(v, p) for v, p in items]
        torch.cuda.synchronize()
        t_single = time.monotonic() - t0

        t1 = time.monotonic()
        batched = qp.call_batch(items)
        torch.cuda.synchronize()
        t_batch = time.monotonic() - t1

    max_top_diff = 0.0
    max_sh_diff = 0.0
    min_top_cos = 1.0
    min_sh_cos = 1.0
    for s_tup, b_tup in zip(singles, batched, strict=True):
        ts, tb = s_tup[0].float(), b_tup[0].float()
        max_top_diff = max(max_top_diff, float((ts - tb).abs().max().item()))
        min_top_cos = min(min_top_cos, float(torch.nn.functional.cosine_similarity(ts.flatten()[None], tb.flatten()[None]).item()))
        for sh_s, sh_b in zip(s_tup[1:], b_tup[1:], strict=True):
            ss, sb = sh_s.float(), sh_b.float()
            max_sh_diff = max(max_sh_diff, float((ss - sb).abs().max().item()))
            min_sh_cos = min(min_sh_cos, float(torch.nn.functional.cosine_similarity(ss.flatten()[None], sb.flatten()[None]).item()))

    rep = dict(
        batch_size=bsz,
        shallow_blocks=list(shallow_blocks),
        single_seconds=round(t_single, 3),
        batch_seconds=round(t_batch, 3),
        speedup=round(t_single / max(t_batch, 1e-6), 2),
        min_top_cos=round(min_top_cos, 6),
        min_shallow_cos=round(min_sh_cos, 6),
        max_top_abs_diff=round(max_top_diff, 5),
        max_shallow_abs_diff=round(max_sh_diff, 5),
    )
    print(json.dumps(rep, indent=2), flush=True)
    if min_top_cos < 0.999 or min_sh_cos < 0.999 or max_top_diff > 0.25 or max_sh_diff > 0.25:
        raise SystemExit("QWEN_BATCH_PARITY_FAILED")
    print("QWEN_BATCH_PARITY_OK", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
