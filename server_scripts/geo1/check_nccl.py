"""Fail early on a bad GPU or an unusable single-node NCCL communicator."""
from datetime import timedelta
import os

import torch
import torch.distributed as dist


def main():
    rank = int(os.environ["LOCAL_RANK"])
    size = int(os.environ["NUM_GPUS"])
    visible = torch.cuda.device_count()
    if size not in (4, 8) or visible != size or int(os.environ["WORLD_SIZE"]) != size:
        raise RuntimeError(f"Expected {size} GPUs, visible={visible}, world={os.environ['WORLD_SIZE']}")
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    value = torch.tensor([rank + 1.0], device=device)
    torch.cuda.synchronize(device)
    print(f"[geo1] CUDA OK rank={rank} {torch.cuda.get_device_name(device)}", flush=True)
    try:
        dist.init_process_group("nccl", device_id=device, timeout=timedelta(seconds=90))
        dist.all_reduce(value)
        # Exercise the same int64 count reduction as the geometry loss.
        counts = torch.zeros(4, 2, dtype=torch.int64, device=device)
        counts[rank % 4] = 1
        dist.all_reduce(counts)
        total = value.item()
        if total != size * (size + 1) // 2 or not (counts == size // 4).all().item():
            raise RuntimeError(f"Incorrect NCCL all-reduce on rank {rank}: sum={total}, counts={counts}")
        dist.barrier()
        if rank == 0:
            print(f"[geo1] NCCL PASS ranks={size} sum={total:g} NVLS={os.environ['NCCL_NVLS_ENABLE']}", flush=True)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
