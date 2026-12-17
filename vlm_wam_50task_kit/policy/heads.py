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


def positions(h, w, width=WIDTH):
    if width % 4 != 0:
        raise ValueError(f"Model width must be divisible by 4, got {width}")
    y, x = torch.meshgrid((torch.arange(h) + .5) / h, (torch.arange(w) + .5) / w, indexing="ij")
    scale = torch.arange(1, width // 4 + 1) * math.pi
    return torch.cat([f(axis[..., None] * scale) for axis in (x, y)
                      for f in (torch.sin, torch.cos)], dim=-1)


def _unpatch_cells(values, channels=48):
    parts = values.split([h * w for h, w in WAN], dim=1)
    panels = [v.reshape(v.shape[0], h, w, -1) for v, (h, w) in zip(parts, WAN)]
    grid = torch.cat([panels[0], torch.cat(panels[1:], dim=2)], dim=1)
    return (grid.reshape(values.shape[0], 12, 10, 2, 2, channels).permute(0, 5, 1, 3, 2, 4)
            .reshape(values.shape[0], channels, 24, 20))


class AttentionBlock(nn.Module):
    def __init__(self, ff, width=WIDTH, num_heads=None):
        super().__init__()
        if num_heads is None:
            num_heads = max(4, width // 48) if width % 48 == 0 else 4
        self.xnorm = nn.LayerNorm(width)
        self.mnorm = nn.LayerNorm(width)
        self.ffnorm = nn.LayerNorm(width)
        self.attn = nn.MultiheadAttention(width, num_heads, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(width, ff), nn.GELU(), nn.Linear(ff, width))

    def forward(self, x, memory, blocked):
        memory = self.mnorm(memory)
        update, _ = self.attn(self.xnorm(x), memory, memory, attn_mask=blocked, need_weights=False)
        x = x + update
        return x + self.ff(self.ffnorm(x))


class _Base(nn.Module):
    def __init__(self, mode, width=WIDTH, num_blocks=2, num_heads=None):
        super().__init__()
        self.mode = mode
        self.width = width
        self.src = WAN if mode == "B0+" else QWEN
        self.proj = nn.Linear(192 if mode == "B0+" else 2560, width)
        self.cam = nn.Parameter(torch.zeros(3, width))
        base_ff = 976 if mode == "B0+" else 384
        self.blocks = nn.ModuleList([AttentionBlock(base_ff, width=width, num_heads=num_heads) for _ in range(num_blocks)])
        self.out = nn.Linear(width, 192)
        if mode == "B0+":
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)
        for i, ((h, w), (qh, qw)) in enumerate(zip(self.src, WAN)):
            self.register_buffer(f"mp{i}", positions(h, w, width))
            self.register_buffer(f"qp{i}", positions(qh, qw, width))
        source_cam = torch.cat([torch.full((h*w,), i) for i, (h, w) in enumerate(self.src)])
        query_cam = torch.cat([torch.full((h*w,), i) for i, (h, w) in enumerate(WAN)])
        self.register_buffer("blocked", F.pad(query_cam[:, None] != source_cam[None, :], (0, 1), value=False))

    def forward(self, z, q, return_hidden=False):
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
        prediction = _unpatch_cells(self.out(x)).unsqueeze(2)
        result = z + prediction if self.mode == "B0+" else prediction
        if return_hidden:
            return result, x
        return result


def _refiner(channels):
    conv = nn.Sequential(nn.Conv2d(48, channels, 3, padding=1, padding_mode="replicate"),
                        nn.SiLU(), nn.Conv2d(channels, 48, 3, padding=1, padding_mode="replicate"))
    nn.init.zeros_(conv[-1].weight)
    nn.init.zeros_(conv[-1].bias)
    return conv


class ResidualRefiner(nn.Module):
    """Multi-layer per-camera residual conv refiner for fine edges and gripper/object contacts."""
    def __init__(self, channels, layers=3):
        super().__init__()
        groups = 8 if channels % 8 == 0 else (4 if channels % 4 == 0 else 1)
        self.stem = nn.Sequential(
            nn.Conv2d(48, channels, 3, padding=1, padding_mode="replicate"),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.GroupNorm(groups, channels),
                nn.SiLU(),
                nn.Conv2d(channels, channels, 3, padding=1, padding_mode="replicate"),
                nn.GroupNorm(groups, channels),
                nn.SiLU(),
                nn.Conv2d(channels, channels, 3, padding=1, padding_mode="replicate"),
            )
            for _ in range(max(1, layers - 1))
        ])
        self.head = nn.Conv2d(channels, 48, 3, padding=1, padding_mode="replicate")
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        h = self.stem(x)
        for blk in self.blocks:
            h = h + blk(h)
        return self.head(h)


class MultiTaskHead(nn.Module):
    def __init__(self, mode, refiner_channels=64, ff_widths=None, *, single_task=False,
                 model_width=WIDTH, num_blocks=2, refiner_layers=2, shallow_gate=False, shallow_dim=192,
                 spatial_gate=False, dual_shallow=False):
        super().__init__()
        if mode not in MT_FF or (single_task and mode != "M1+"):
            raise ValueError(f"Unsupported mode: {mode}")
        if spatial_gate and mode == "M1+" and not shallow_gate:
            shallow_gate = True
        is_v1 = (model_width == WIDTH and num_blocks == 2 and refiner_layers == 2
                 and not shallow_gate and not spatial_gate and not dual_shallow)
        if ff_widths is None:
            if single_task:
                ff_widths = (284, 284)
            elif is_v1:
                ff_widths = MT_FF[mode]
            else:
                ff_widths = (model_width * 4,) * num_blocks
        elif len(ff_widths) == 1 and num_blocks > 1:
            ff_widths = tuple(ff_widths) * num_blocks
        if len(ff_widths) != num_blocks or min(*ff_widths, refiner_channels, model_width, num_blocks, refiner_layers) < 1:
            raise ValueError("Invalid head dimensions or block count")
        self.mode = mode
        self.shallow_gate = bool(shallow_gate and mode == "M1+")
        self.spatial_gate = bool(spatial_gate and mode == "M1+")
        self.dual_shallow = bool(dual_shallow and mode == "M1+")
        if is_v1:
            # Preserve the archived initialization order and therefore the exact seeded
            # starting weights as well as the state-dict names of the trained V1 heads.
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
        else:
            if single_task:
                raise ValueError("V2/V3 head options apply to multi-task mode only")
            self.base = _Base(mode, width=model_width, num_blocks=num_blocks)
            self.base.blocks = nn.ModuleList([AttentionBlock(w, width=model_width) for w in ff_widths])
            self.refiner = _refiner(refiner_channels) if refiner_layers <= 2 else ResidualRefiner(refiner_channels, refiner_layers)
            if mode == "M1+":
                self.shallow_norm = nn.LayerNorm(1024, elementwise_affine=False)
                if self.dual_shallow:
                    self.shallow_early_norm = nn.LayerNorm(1024, elementwise_affine=False)
                shallow_in_ch = 2048 if self.dual_shallow else 1024
                if self.shallow_gate:
                    self.shallow_in = nn.Sequential(nn.Linear(shallow_in_ch, shallow_dim), nn.GELU())
                    self.shallow_head_conv = nn.Sequential(
                        nn.Conv2d(shallow_dim, shallow_dim, 3, padding=1, padding_mode="replicate"),
                        nn.GELU(),
                    )
                    self.shallow_wrist_down = nn.Sequential(
                        nn.Conv2d(shallow_dim, shallow_dim, 3, stride=2, padding=1, padding_mode="replicate"),
                        nn.GELU(),
                    )
                    self.shallow_out = nn.Conv2d(shallow_dim, 48, 1)
                    nn.init.normal_(self.shallow_out.weight, std=1e-3)
                    nn.init.zeros_(self.shallow_out.bias)
                    gate_out_dim = 4 if self.spatial_gate else 192
                    self.shallow_gate_proj = nn.Linear(model_width, gate_out_dim)
                    nn.init.zeros_(self.shallow_gate_proj.weight)
                    nn.init.constant_(self.shallow_gate_proj.bias, -1.5 if self.spatial_gate else -2.0)
                else:
                    self.shallow_project = nn.Linear(shallow_in_ch, 48)
                    nn.init.zeros_(self.shallow_project.weight)
                    nn.init.zeros_(self.shallow_project.bias)

    def _encode_shallow_tokens(self, shallow, shallow_early=None):
        s_mid = self.shallow_norm(shallow)
        if self.dual_shallow:
            if shallow_early is None:
                raise ValueError("dual_shallow=True requires shallow_early input")
            s_early = self.shallow_early_norm(shallow_early)
            return torch.cat((s_mid, s_early), dim=-1)
        return s_mid

    def forward(self, z=None, q=None, shallow=None, shallow_early=None, return_parts=False,
                return_gate_logits=False, *, shallow_scale=None, gate_affine=None):
        gate_logits = None
        if self.shallow_gate:
            base_out, hidden = self.base(z, q, return_hidden=True)
            mixed = base_out.squeeze(2)
            s = self.shallow_in(self._encode_shallow_tokens(shallow, shallow_early)).permute(0, 1, 4, 2, 3)
            if shallow_scale is not None:
                if shallow_scale.shape != (*s.shape[:3], 1, 1):
                    raise ValueError("Expected one multiplier per sample, camera and shallow channel")
                s = s * shallow_scale.to(s.dtype)
            head, left, right = s.unbind(1)
            head = self.shallow_out(head + self.shallow_head_conv(head))
            left = self.shallow_out(self.shallow_wrist_down(left))
            right = self.shallow_out(self.shallow_wrist_down(right))
            gate_ch = 1 if self.spatial_gate else 48
            if gate_affine is not None:
                scale, shift = gate_affine
                hidden = hidden * scale + shift
            gate_logits = _unpatch_cells(self.shallow_gate_proj(hidden), channels=gate_ch)
            gate = torch.sigmoid(gate_logits)
            mixed = mixed + gate * pack_panels(head, left, right)
        else:
            mixed = self.base(z, q).squeeze(2)
            if self.mode == "M1+":
                projected = self.shallow_project(self._encode_shallow_tokens(shallow, shallow_early)).permute(0, 1, 4, 2, 3)
                head, left, right = projected.unbind(1)
                mixed = mixed + pack_panels(head, F.avg_pool2d(left, 2), F.avg_pool2d(right, 2))
        delta = pack_panels(*(self.refiner(p) for p in camera_panels(mixed)))
        z_hat = (mixed + delta).unsqueeze(2).to(torch.bfloat16)
        if return_parts:
            out = dict(z_hat=z_hat, mixed=mixed.unsqueeze(2), delta=delta.unsqueeze(2))
            if gate_logits is not None:
                out["gate_logits"] = gate_logits
            return out
        if return_gate_logits:
            return z_hat, gate_logits
        return z_hat


def foreground_loss(z_hat, target, foreground):
    """FP32 1+3m weighted MSE. Half on the entire mosaic, half averaged over three views."""
    error = (z_hat.float() - target.float()).square().mean(dim=(1, 2))
    weights = 1 + 3 * foreground.float()

    def average(panel, weight):
        return (panel * weight).sum(dim=(-2, -1)) / weight.sum(dim=(-2, -1))

    views = [average(p, w) for p, w in zip(camera_panels(error), camera_panels(weights))]
    return 0.5 * average(error, weights).mean() + torch.stack(views).mean() * 0.5


def spatial_gate_loss(gate_logits, foreground, pos_weight=2.0):
    """FP32 view-balanced BCE supervising the 1-channel spatial gate with exact Clean foreground mask."""
    if gate_logits is None or gate_logits.shape[1] != 1:
        raise ValueError("spatial_gate_loss expects [B, 1, 24, 20] gate logits")
    logits = gate_logits.squeeze(1).float()
    target = (foreground.float() > 0.0).float()
    pw = logits.new_tensor(float(pos_weight))
    bce = F.binary_cross_entropy_with_logits(logits, target, pos_weight=pw, reduction="none")
    views = [panel.mean(dim=(-2, -1)) for panel in camera_panels(bce)]
    return 0.5 * bce.mean() + 0.5 * torch.stack(views).mean()
