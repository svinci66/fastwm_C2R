"""Joint training from scratch with state-conditioned shallow features and spatial gates."""
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

STATS_SHA256 = "7a02c46cfc8c5e746c0afbe41fca73f723eda34cbc083f8ca54f76d8f7468095"
V6B_CONFIG = dict(v6b_recipe=1, v6b_limit=0.25, state_stats_sha256=STATS_SHA256)


class StateTransform:
    """FastWAM RoboTwin global z-score on CPU, without loading the action model in DDP."""

    def __init__(self, path):
        from policy.inference import file_sha256
        if file_sha256(path) != STATS_SHA256:
            raise ValueError("Unexpected FastWAM dataset_stats.json")
        stats = json.loads(Path(path).read_text())["state"]["default"]
        mean, std = [torch.tensor(stats["global_" + key], dtype=torch.float32) for key in ("mean", "std")]
        self.scale = 1.0 / (std + 1e-8)
        self.offset = -mean / (std + 1e-8)

    def __call__(self, states, device):
        x = torch.from_numpy(np.asarray(states, dtype=np.float32))
        if x.ndim != 2 or x.shape[1] != 14 or not x.isfinite().all():
            raise ValueError("Expected finite 14D states")
        return (x * self.scale + self.offset).clamp(-5, 5).to(device, dtype=torch.bfloat16)


class V6BHead(nn.Module):
    requires_state = dual_shallow = spatial_gate = shallow_gate = True
    mode = "M1+"

    def __init__(self, visual, limit=0.25):
        super().__init__()
        if not (visual.dual_shallow and visual.spatial_gate and visual.mode == self.mode and 0 < limit < 1):
            raise ValueError("V6-B needs a dual shallow head with spatial gating")
        self.visual = visual
        self.limit = limit
        self.channels = visual.shallow_out.in_channels
        self.width = visual.base.width
        self.state_net = nn.Sequential(nn.Linear(14, 128), nn.SiLU(),
                                       nn.Linear(128, 3 * self.channels + 2 * self.width))
        # Preserve the independently initialized visual head at step zero.
        nn.init.zeros_(self.state_net[-1].weight)
        nn.init.zeros_(self.state_net[-1].bias)

    def forward(self, q, shallow, shallow_early, state, return_gate_logits=False, return_parts=False):
        if state.shape != (q.shape[0], 14):
            raise ValueError("Expected one normalized state per sample")
        mod = self.limit * self.state_net(state).tanh()
        channels, gain, shift = mod.split((3 * self.channels, self.width, self.width), dim=1)
        return self.visual(q=q, shallow=shallow, shallow_early=shallow_early,
                           shallow_scale=(1 + channels).reshape(-1, 3, self.channels, 1, 1),
                           gate_affine=(1 + gain[:, None], shift[:, None]),
                           return_gate_logits=return_gate_logits, return_parts=return_parts)


def check_training_inputs(contract):
    """Match the registered Clean run using digests only. No V3 weights are needed."""
    expected = dict(
        manifest_sha256="d8fd9aa47589702673e54e204d54d646b0eeb13ff009e7c5b6294127411e6fa7",
        external_textures_sha256="92d06591f9eed2861b37e9e05b9e68d59dd35880e3fe70355c92738823da976c",
        frozen_assets_sha256=dict(qwen="e642728b7ac4de20d84125241b8a89deef04cf9b4cda4a43f85a0ad0fbdd2b0f",
                                  vae="0e913a2ca571c75fcb63385a8edadcca73454af5842596cb1ad11e4142590996"))
    for key, value in expected.items():
        if contract.get(key) != value:
            raise ValueError(f"V6-B training input differs from the registered Clean run: {key}")
