"""Extend V3's sampler without reordering, redrawing or reseeding any V3 examples."""
from pathlib import Path

from training.stream import BalancedBatches as V3Batches, CleanStream as V3Stream


class BalancedBatches(V3Batches):
    def item(self, slot):
        if not self.dynamic_aug:
            raise ValueError("D1 requires dynamic V3 augmentation")
        return (*super().item(slot), int(slot))


class CleanStream(V3Stream):
    def __init__(self, root, background=None, aug_profile="v3", *, bank_path):
        if aug_profile != "v3":
            raise ValueError("D1 requires the V3 profile")
        super().__init__(root, background, aug_profile)
        self.bank = Path(bank_path)
        self.task_index = {name: i for i, name in enumerate(self.tasks)}

    def __getitem__(self, item):
        index, variant, epoch, slot = item
        row = self.rows[index]
        if (slot % 4 == 0) != (variant == 0):
            raise ValueError("Lost the original V3 slot")
        if slot % 4 == 3:
            from d1_augment import load_d1_sample
            sample = load_d1_sample(self.root, row, variant, self.background, epoch, slot, self.bank)
            sample["variant"] = variant
            if sample["d1_count"] not in (0, 1, 2):
                raise ValueError("Invalid insertion count")
        else:
            sample = super().__getitem__(item[:3])
        sample["task_index"] = self.task_index[row["task"]]
        return sample
