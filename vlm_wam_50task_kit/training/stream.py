"""Clean-only frame streaming with a rank-independent, position-addressable exposure schedule."""
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

from data_tools.frames import load_sample, records


class CleanStream:
    def __init__(self, root, background=None):
        self.root = Path(root)
        self.background = background
        self.rows = records(self.root, split="train")
        grouped = defaultdict(list)
        for i, row in enumerate(self.rows):
            if row["split"] != "train" or not row["instruction"].strip():
                raise ValueError("Invalid training manifest")
            grouped[row["task"]].append(i)
        self.tasks = sorted(grouped)
        self.indices = [grouped[task] for task in self.tasks]

    def __getitem__(self, item):
        index, variant = item
        sample = load_sample(self.root, self.rows[index], variant, self.background)
        sample["variant"] = variant
        return sample


class BalancedBatches:
    """Shuffle each per-task pool without replacement and shard the same global batch on all ranks."""
    def __init__(self, indices, batch, rank, world, seed, start, end):
        if not indices or batch % 4 or batch % world:
            raise ValueError("Global batch must divide evenly across ranks and contain 25% identities")
        self.indices = indices
        self.count = len(indices)
        self.batch = batch
        self.rank = rank
        self.local_batch = batch // world
        self.seed = seed
        self.start = start
        self.end = end
        self.task_order = np.random.default_rng(seed).permutation(self.count)

    @lru_cache(maxsize=256)
    def permutation(self, task, kind, epoch, size):
        rng = np.random.default_rng([self.seed, task, kind, epoch])
        return rng.permutation(size)

    def item(self, slot):
        group, phase = divmod(slot, 4)
        kind = int(phase != 0)
        ordinal = group if not kind else group * 3 + phase - 1
        task_pos = (ordinal + kind) % self.count
        task = int(self.task_order[task_pos])
        pool = self.indices[task]
        size = len(pool) * (3 if kind else 1)
        epoch, offset = divmod(ordinal // self.count, size)
        position = int(self.permutation(task, kind, epoch, size)[offset])
        if kind:
            row, variant = divmod(position, 3)
            return pool[row], variant + 1
        return pool[position], 0

    def __len__(self):
        return self.end - self.start

    def __iter__(self):
        begin = self.rank * self.local_batch
        for step in range(self.start, self.end):
            rng = np.random.default_rng([self.seed, step, 345782])
            slots = step * self.batch + rng.permutation(self.batch)[begin:begin + self.local_batch]
            yield [self.item(int(slot)) for slot in slots]


def samples_as_list(samples):
    return samples
