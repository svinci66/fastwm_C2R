"""The locked alignment heads. Camera order throughout is head, left wrist, right wrist."""
import math

import torch
from torch import nn
from torch.nn import functional as F

WAN = ((8, 10), (4, 5), (4, 5))
QWEN = ((8, 10),) * 3
WIDTH = 192
MT_FF = {"B0+": (1761, 2064), "M1+": (1267, 1248)}


def pack_panels(head, left, right):
    return torch.cat((head, torch.cat((left, right), dim=-1)), dim=-2)


def camera_panels(tensor):
    return tensor[..., :16, :], tensor[..., 16:, :10], tensor[..., 16:, 10:]


def patch(z):
    batch = z.shape[0]
    return (z[:, :, 0].reshape(batch, 48, 12, 2, 10, 2)
            .permute(0, 2, 4, 3, 5, 1).reshape(batch, 12, 10, 192))


def positions(h, w):
    y, x = torch.meshgrid((torch.arange(h) + .5) / h, (torch.arange(w) + .5) / w, indexing="ij")
    scale = torch.arange(1, WIDTH // 4 + 1) * math.pi
    return torch.cat([f(axis[..., None] * scale) for axis in (x, y)
                      for f in (torch.sin, torch.cos)], dim=-1)


class AttentionBlock(nn.Module):
    def __init__(self, ff):
        super().__init__()
        self.xnorm = nn.LayerNorm(WIDTH)
        self.mnorm = nn.LayerNorm(WIDTH)
        self.ffnorm = nn.LayerNorm(WIDTH)
        self.attn = nn.MultiheadAttention(WIDTH, 4, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(WIDTH, ff), nn.GELU(), nn.Linear(ff, WIDTH))

    def forward(self, x, memory, blocked):
        memory = self.mnorm(memory)
        update, _ = self.attn(self.xnorm(x), memory, memory, attn_mask=blocked, need_weights=False)
        x = x + update
        return x + self.ff(self.ffnorm(x))


class _Base(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.src = WAN if mode == "B0+" else QWEN
        self.proj = nn.Linear(192 if mode == "B0+" else 2560, WIDTH)
        self.cam = nn.Parameter(torch.zeros(3, WIDTH))
        base_ff = 976 if mode == "B0+" else 384
        self.blocks = nn.ModuleList([AttentionBlock(base_ff) for _ in range(2)])
        self.out = nn.Linear(WIDTH, 192)
        if mode == "B0+":
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)
        for i, ((h, w), (qh, qw)) in enumerate(zip(self.src, WAN)):
            self.register_buffer(f"mp{i}", positions(h, w))
            self.register_buffer(f"qp{i}", positions(qh, qw))
        source_cam = torch.cat([torch.full((h*w,), i) for i, (h, w) in enumerate(self.src)])
        query_cam = torch.cat([torch.full((h*w,), i) for i, (h, w) in enumerate(WAN)])
        self.register_buffer("blocked", F.pad(query_cam[:, None] != source_cam[None, :], (0, 1), value=False))

    def forward(self, z, q):
        if self.mode == "B0+":
            grid = patch(z)
            panels = (grid[:, :8], grid[:, 8:, :5], grid[:, 8:, 5:])
            summary = torch.cat([p.flatten(1, 2) for p in panels], dim=1).mean(dim=1, keepdim=True)
        else:
            panels = [q[:, i*80:(i+1)*80].reshape(-1, 8, 10, 2560) for i in range(3)]
            summary = q[:, -1:]
        queries, memory = [], []
        for i, panel in enumerate(panels):
            local = self.proj(panel)
            resized = F.adaptive_avg_pool2d(local.permute(0, 3, 1, 2), WAN[i]).permute(0, 2, 3, 1)
            queries.append((resized + getattr(self, f"qp{i}") + self.cam[i]).flatten(1, 2))
            memory.append((local + getattr(self, f"mp{i}") + self.cam[i]).flatten(1, 2))
        memory.append(self.proj(summary))
        x, memory = torch.cat(queries, dim=1), torch.cat(memory, dim=1)
        for block in self.blocks:
            x = block(x, memory, self.blocked)
        values = self.out(x).split([h*w for h, w in WAN], dim=1)
        panels = [v.reshape(v.shape[0], h, w, -1) for v, (h, w) in zip(values, WAN)]
        grid = torch.cat([panels[0], torch.cat(panels[1:], dim=2)], dim=1)
        prediction = (grid.reshape(x.shape[0], 12, 10, 2, 2, 48).permute(0, 5, 1, 3, 2, 4)
                      .reshape(x.shape[0], 48, 1, 24, 20))
        return z + prediction if self.mode == "B0+" else prediction


def _refiner(channels):
    conv = nn.Sequential(nn.Conv2d(48, channels, 3, padding=1, padding_mode="replicate"),
                        nn.SiLU(), nn.Conv2d(channels, 48, 3, padding=1, padding_mode="replicate"))
    nn.init.zeros_(conv[-1].weight)
    nn.init.zeros_(conv[-1].bias)
    return conv


class MultiTaskHead(nn.Module):
    def __init__(self, mode, refiner_channels=64, ff_widths=None, *, single_task=False):
        super().__init__()
        if mode not in MT_FF or (single_task and mode != "M1+"):
            raise ValueError(f"Unsupported mode: {mode}")
        ff_widths = ff_widths or ((284, 284) if single_task else MT_FF[mode])
        if len(ff_widths) != 2 or min(*ff_widths, refiner_channels) < 1:
            raise ValueError("The two FF widths and convolution channel count must be positive")
        self.mode = mode
        # Preserve the archived initialization order and therefore the exact seeded
        # starting weights as well as the state-dict names of the trained heads.
        self.base = _Base(mode)
        single_ff = 940 if mode == "B0+" else 284
        self.base.blocks = nn.ModuleList([AttentionBlock(single_ff) for _ in range(2)])
        self.refiner = _refiner(32)
        if mode == "M1+":
            self.shallow_norm = nn.LayerNorm(1024, elementwise_affine=False)
            self.shallow_project = nn.Linear(1024, 48)
            nn.init.zeros_(self.shallow_project.weight)
            nn.init.zeros_(self.shallow_project.bias)
        if not single_task:
            self.base.blocks = nn.ModuleList([AttentionBlock(width) for width in ff_widths])
            self.base.blocks[0].ff[0] = nn.Linear(WIDTH, ff_widths[0], bias=False)
            self.refiner = _refiner(refiner_channels)
        elif tuple(ff_widths) != (284, 284) or refiner_channels != 32:
            raise ValueError("The single-task reference uses FF widths (284,284) and 32 convolution channels")

    def forward(self, z=None, q=None, shallow=None, return_parts=False):
        mixed = self.base(z, q).squeeze(2)
        if self.mode == "M1+":
            projected = self.shallow_project(self.shallow_norm(shallow)).permute(0, 1, 4, 2, 3)
            head, left, right = projected.unbind(1)
            mixed = mixed + pack_panels(head, F.avg_pool2d(left, 2), F.avg_pool2d(right, 2))
        delta = pack_panels(*(self.refiner(p) for p in camera_panels(mixed)))
        z_hat = (mixed + delta).unsqueeze(2).to(torch.bfloat16)
        if return_parts:
            return dict(z_hat=z_hat, mixed=mixed.unsqueeze(2), delta=delta.unsqueeze(2))
        return z_hat


def foreground_loss(z_hat, target, foreground):
    """FP32 1+3m weighted MSE. Half on the entire mosaic, half averaged over three views."""
    error = (z_hat.float() - target.float()).square().mean(dim=(1, 2))
    weights = 1 + 3 * foreground.float()

    def average(panel, weight):
        return (panel * weight).sum(dim=(-2, -1)) / weight.sum(dim=(-2, -1))

    views = [average(p, w) for p, w in zip(camera_panels(error), camera_panels(weights))]
    return 0.5 * average(error, weights).mean() + torch.stack(views).mean() * 0.5
