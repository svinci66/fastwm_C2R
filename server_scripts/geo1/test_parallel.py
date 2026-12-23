"""CPU regression test for Geo1's four- and eight-rank loss normalization.

Run directly on Linux with PyTorch and Gloo. No model downloads or GPUs needed.
"""
import os
import tempfile
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def worker(rank, store, probe, pred, clean, cases):
    from geometry import alignment

    dist.init_process_group("gloo", init_method=store, world_size=8, rank=rank, timeout=timedelta(seconds=60))
    try:
        local = slice(8 * rank, 8 * (rank + 1))
        for area, expected, grad in cases:
            x = pred[local].requires_grad_()
            loss = alignment(probe, x, clean[local], area[local])
            loss.backward()
            losses = [torch.zeros_like(loss) for _ in range(8)]
            dist.all_gather(losses, loss.detach())
            # Compare the original groups and the derivative after DDP averaging.
            torch.testing.assert_close(torch.stack(losses).view(4, 2).mean(1), expected, atol=1e-8, rtol=1e-5)
            torch.testing.assert_close(x.grad / 8, grad[local], atol=1e-9, rtol=1e-4)
    finally:
        dist.destroy_process_group()


def main():
    from geometry import Geometry, alignment

    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    torch.set_num_threads(1)
    torch.manual_seed(17)
    probe = Geometry().eval().requires_grad_(False)
    pred = torch.randn(64, 48, 1, 24, 20)
    clean = torch.randn_like(pred)
    uneven = torch.zeros(64, 480, 2)
    uneven[8:16, :, 0] = .05
    uneven[16:24, :3, 1] = .95
    uneven[24:32, :200, 1] = .5
    uneven[48:] = torch.rand_like(uneven[48:])
    cases = []
    for area in (uneven, torch.zeros_like(uneven)):
        x = pred.clone().requires_grad_()
        losses = torch.stack([alignment(probe, p, t, a)
                              for p, t, a in zip(x.chunk(4), clean.chunk(4), area.chunk(4))])
        losses.mean().backward()
        cases.append((area, losses.detach(), x.grad))
    with tempfile.TemporaryDirectory() as tmp:
        store = (Path(tmp) / "store").as_uri()
        mp.start_processes(worker, args=(store, probe, pred, clean, cases), nprocs=8, start_method="fork")
    print("Geo1 CPU Gloo passed: 8 x 8 and 4 x 16 agree on losses and gradients")


if __name__ == "__main__":
    main()
