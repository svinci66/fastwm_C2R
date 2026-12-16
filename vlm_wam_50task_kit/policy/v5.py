"""V5 candidate C. Condition the two shallow Qwen scales on the current robot state."""
import numpy as np
import torch
from torch import nn

from policy.v4 import V3_SHA256


V5_CONFIG = dict(v5_parent_sha256=V3_SHA256, v5_gain_limit=0.25, stream_offset=10350)


@torch.no_grad()
def normalized_states(policy, states):
    """Use the same transform and precision as FastWAM's own proprioception token."""
    array = np.asarray(states, dtype=np.float32)
    if array.ndim != 2 or array.shape[1] != 14 or not np.isfinite(array).all():
        raise ValueError("Expected a batch of finite 14D robot states")
    values = torch.cat([policy._normalize_state(row) for row in array], dim=0)
    if values.shape != array.shape or not torch.isfinite(values).all():
        raise ValueError("Invalid FastWAM state normalization")
    return values.to(device=policy.model.device, dtype=policy.model.torch_dtype)


class V5Head(nn.Module):
    requires_state = True

    def __init__(self, parent, limit=0.25):
        super().__init__()
        if not (parent.mode == "M1+" and parent.dual_shallow and parent.spatial_gate
                and parent.shallow_out.in_channels == 192 and 0 < limit < 1):
            raise ValueError("Expected the V3 spatial dual-shallow M1+ head and a bounded gain")
        self.mode = parent.mode
        self.dual_shallow = self.spatial_gate = self.shallow_gate = True
        self.parent = parent.requires_grad_(False)
        for module in (parent.shallow_in, parent.shallow_head_conv, parent.shallow_wrist_down,
                       parent.shallow_out, parent.refiner.head):
            module.requires_grad_(True)
        self.limit = float(limit)
        self.gain = nn.Sequential(nn.Linear(14, 128), nn.SiLU(), nn.Linear(128, 3 * 192))
        nn.init.zeros_(self.gain[-1].weight)
        nn.init.zeros_(self.gain[-1].bias)

    def train(self, mode=True):
        super().train(mode)
        self.parent.base.eval()
        self.parent.shallow_gate_proj.eval()
        return self

    def channel_scales(self, state):
        logits = self.gain(state).reshape(-1, 3, 192, 1, 1)
        return 1.0 + self.limit * logits.tanh()

    def forward(self, q, shallow, shallow_early, state):
        if state.shape != (q.shape[0], 14):
            raise ValueError("Provide one normalized state for each input")
        return self.parent(q=q, shallow=shallow, shallow_early=shallow_early,
                           shallow_scale=self.channel_scales(state))
