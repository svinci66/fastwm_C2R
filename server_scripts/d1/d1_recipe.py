"""D1 training invariants and per-task placement counters. No renderer imports here."""
import json

import torch
import torch.distributed as dist

from training.features import file_digest

INITIAL = "5f9870c65cc3aee7283040a2e71d913580c80af8f2df52ddf8f941a9195df9ef"
REF = "3fb3c563d847f1e39dacd70b86a0ce347e5e05de8c5d3811b9ac082d398e47e6"
NAME = "mt_m1_50t_v3_d1"
COLUMNS = ["identity", "v3", "fallback", "one", "two"]


def reference(root):
    ref = root.parent / "training/mt_m1_50t_v3/checkpoints/step_010350.pt"
    if file_digest(ref) != REF:
        raise ValueError("Expected original V3 A")
    return torch.load(ref, weights_only=True, map_location="cpu", mmap=True)["config"]


def recipe(root):
    return dict(version=1, world_size=8, slot_mod4=3, reference=REF,
                bank_sha256=file_digest(root / "bank.npz"),
                code_sha256=file_digest(root / "snapshot.json"),
                scripts_sha256=file_digest(root / "files.sha256"))


def train_check(contract, head_digest, out, world):
    root = out.parents[1]
    if head_digest != INITIAL or world != 8 or out.name != NAME:
        raise ValueError("Expected seed 17 V3 initialization on eight GPUs")
    expected = reference(root)
    if contract != expected:
        changed = [k for k in expected.keys() | contract.keys() if expected.get(k) != contract.get(k)]
        raise ValueError(f"V3 recipe or assets changed: {changed}")
    contract["d1"] = recipe(root)
    if json.loads((root / "qa.json").read_text())["recipe"] != contract["d1"]:
        raise ValueError("D1 materials or source changed after validation")


def validate_counts(counts, step):
    # Columns indicate the actual number of objects substituted on D1 slots.
    t = torch.as_tensor(counts, dtype=torch.int64, device="cpu")
    if tuple(t.shape) != (46, 5) or t.min().item() < 0:
        raise ValueError("Invalid placement counters")
    grouped = torch.stack([t[:, 0], t[:, 1], t[:, 2:].sum(1)], dim=1)
    if grouped.sum(0).tolist() != [16 * step, 32 * step, 16 * step]:
        raise ValueError("Incorrect global D1 exposure mix")
    if step == 10350 and not (grouped == torch.tensor([3600, 7200, 3600])).all():
        raise ValueError("Incorrect final per-task D1 exposure mix")
    return t


class ExposureLog:
    def __init__(self, previous, start, rank):
        prior = validate_counts(previous, start) if start else torch.zeros(46, 5, dtype=torch.int64)
        # All-reduce combines the historical prefix exactly once on resume.
        self.local = prior if rank == 0 else torch.zeros_like(prior)

    def add(self, samples):
        for sample in samples:
            col = 2 + sample["d1_count"] if "d1_count" in sample else int(sample["variant"] != 0)
            self.local[sample["task_index"], col] += 1

    def snapshot(self, step, device):
        combined = self.local.to(device, copy=True)
        dist.all_reduce(combined)
        return validate_counts(combined.cpu(), step).tolist()
