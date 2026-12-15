"""Frozen V3 plus a bounded, camera-local latent correction."""
import torch
from torch import nn
from torch.nn import functional as F

from policy.heads import camera_panels, pack_panels

V3_SHA256 = "3fb3c563d847f1e39dacd70b86a0ce347e5e05de8c5d3811b9ac082d398e47e6"
V4_CONFIG = dict(v4_parent_sha256=V3_SHA256, v4_limit=0.20, v4_focus_weight=6.0,
                 v4_anchor_weight=0.5, stream_offset=10350)


class V4Head(nn.Module):
    def __init__(self, parent, limit):
        super().__init__()
        if not (parent.dual_shallow and parent.spatial_gate and parent.mode == "M1+"):
            raise ValueError("V4 needs the dual-shallow spatial M1+ head")
        self.mode = parent.mode
        self.dual_shallow = self.spatial_gate = self.shallow_gate = True
        self.parent = parent.eval().requires_grad_(False)
        self.limit = float(limit)
        self.project = nn.Sequential(nn.Linear(2048, 64), nn.GELU())
        self.refine = nn.Sequential(
            nn.Conv2d(64 + 48 + 1, 96, 3, padding=1, padding_mode="replicate"),
            nn.GroupNorm(8, 96), nn.SiLU(),
            nn.Conv2d(96, 96, 3, padding=1, padding_mode="replicate"),
            nn.GroupNorm(8, 96), nn.SiLU(), nn.Conv2d(96, 48, 1),
        )
        nn.init.zeros_(self.refine[-1].weight)
        nn.init.zeros_(self.refine[-1].bias)

    def train(self, mode=True):
        super().train(mode)
        self.parent.eval()
        return self

    def forward(self, q, shallow, shallow_early, return_parts=False, return_gate_logits=False):
        with torch.no_grad():
            base, logits = self.parent(q=q, shallow=shallow, shallow_early=shallow_early,
                                       return_gate_logits=True)
            tokens = self.parent._encode_shallow_tokens(shallow, shallow_early)
            gate = logits.float().sigmoid()
        h, left, right = self.project(tokens).permute(0, 1, 4, 2, 3).unbind(1)
        detail = (h, F.avg_pool2d(left, 2), F.avg_pool2d(right, 2))
        panels = zip(detail, camera_panels(base.squeeze(2)), camera_panels(gate), strict=True)
        raw = pack_panels(*(self.refine(torch.cat((x, z, g.to(z.dtype)), dim=1)) for x, z, g in panels))
        delta = (self.limit * gate * raw.float().tanh()).unsqueeze(2)
        output = (base.float() + delta).to(base.dtype)
        if return_parts:
            return dict(z_hat=output, mixed=base, delta=delta, gate_logits=logits)
        if return_gate_logits:
            return output, logits
        return output


def near_object_robot(entities):
    """Soft image-plane adjacency, never crossing a camera seam. Not a contact label."""
    def local(panel):
        nearby = F.max_pool2d(panel, kernel_size=3, stride=1, padding=1)
        return (panel * nearby.flip(1)).amax(dim=1)
    return pack_panels(*(local(p) for p in camera_panels(entities)))
