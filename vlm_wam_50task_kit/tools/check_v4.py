"""CPU checks for V4 camera boundaries, initialization, loading and retention."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from policy.inference import load_head
from policy.v4 import V4_CONFIG, near_object_robot
from train_ddp import initialize_v4, save_checkpoint, state_digest, v4_save_kind


def check_saves(root):
    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.AdamW(model.parameters())
    for step in range(1, 31051):
        kind = v4_save_kind(step, 31050, 6210)
        if not kind:
            continue
        saved = save_checkpoint(root, step, model, optimizer, V4_CONFIG, recovery=kind == "recovery")
        latest = json.loads((root / "latest.json").read_text())
        assert root / latest["file"] == saved
        assert torch.load(saved, weights_only=True)["step"] == latest["step"] == step
        assert (root / "recovery.pt").exists() == (kind == "recovery")
    names = sorted(p.name for p in root.rglob("*.pt"))
    assert names == [f"step_{step:06}.pt" for step in (6210, 12420, 18630, 24840, 31050)]
    print("Final checkpoint set", names)


def check_adjacency():
    x = torch.zeros(3, 2, 24, 20)
    x[0, 0, 15, 3] = x[0, 1, 16, 3] = 1
    x[1, 0, 20, 9] = x[1, 1, 20, 10] = 1
    x[2, 0, 20, 7] = x[2, 1, 20, 8] = 1
    mask = near_object_robot(x)
    assert mask[:2].sum() == 0 and mask[2].sum() == 2


def check_head(parent, root):
    config = torch.load(parent, weights_only=True, map_location="cpu")["config"]
    contract = {**config, **V4_CONFIG, "steps": 31050, "exposures_per_task": 43200, "gate_loss_weight": 0.0}
    base = load_head("MT-M1+", "cpu", parent)
    before = state_digest(base)
    head = initialize_v4(base, parent, contract).train()
    assert not head.parent.training and not any(p.requires_grad for p in head.parent.parameters())
    opt = torch.optim.AdamW([p for p in head.parameters() if p.requires_grad], lr=3e-4)
    features = dict(q=torch.randn(1, 241, 2560), shallow=torch.randn(1, 3, 16, 20, 1024),
                    shallow_early=torch.randn(1, 3, 16, 20, 1024))
    expected = base(**features)
    initial = head(**features)
    assert torch.equal(initial, expected)
    initial.float().square().mean().backward()
    assert all((p.grad is not None) == p.requires_grad for p in head.parameters())
    opt.step()
    parts = head(**features, return_parts=True)
    assert 0 < parts["delta"].abs().max() <= contract["v4_limit"]
    assert state_digest(base) == before
    path = save_checkpoint(root, 1, head, opt, contract, ema_head=head, recovery=True)
    loaded = load_head("MT-M1+", "cpu", path)
    assert torch.equal(loaded(**features), parts["z_hat"])
    assert state_digest(loaded.parent) == before
    print("V3 identity, frozen parent, adapter update and V4 load passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(17)
    check_adjacency()
    with TemporaryDirectory() as temp:
        check_saves(Path(temp))
    with TemporaryDirectory() as temp:
        check_head(args.parent, Path(temp))
