"""V3 latent head or shared camera-wise float RGB decoder. No policy-side bypass."""
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from policy.encoders import validate_rgb
from policy.heads import MultiTaskHead, camera_panels, pack_panels


def clean_rgb(views, device):
    """Exact released PIL sizes, channel order and BF16 arithmetic. Targets only."""
    validate_rgb(views)
    h, l, r = [np.asarray(Image.fromarray(v).resize(size, Image.Resampling.BILINEAR))
               for v, size in zip(views, ((320, 256), (160, 128), (160, 128)), strict=True)]
    pixels = torch.from_numpy(np.vstack([h, np.hstack([l, r])])).permute(2, 0, 1)
    return pixels.to(device, torch.bfloat16) * (2.0 / 255.0) - 1.0


def encode_rgb(vae, rgb):
    """Wan.encode with one frame per video. No cache, quantization or gradient barrier."""
    if rgb.ndim != 4 or rgb.shape[1:] != (3, 384, 320) or rgb.dtype != torch.bfloat16:
        raise ValueError("Expected normalized floating BF16 RGB [B,3,384,320]")
    if vae.training or any(p.requires_grad for p in vae.parameters()):
        raise RuntimeError("Wan VAE must be in eval mode and frozen")
    with torch.autocast(rgb.device.type, enabled=False):
        z = vae.encode(list(rgb.unsqueeze(2).unbind(0)), device=str(rgb.device), tiled=False,
                       tile_size=(30, 52), tile_stride=(15, 26))
    if isinstance(z, list):
        z = torch.stack(z)
    if z.shape != (len(rgb), 48, 1, 24, 20) or z.dtype != torch.bfloat16:
        raise ValueError("Unexpected Wan shape or precision")
    if rgb.requires_grad and not z.requires_grad:
        raise RuntimeError("Wan VAE dropped the RGB gradient")
    return z


class InterfaceHead(nn.Module):
    def __init__(self, arm):
        super().__init__()
        if arm not in ("L", "Rz", "Rp"):
            raise ValueError(arm)
        self.shared = MultiTaskHead("M1+", 128, [1536], model_width=384, num_blocks=4,
                                    refiner_layers=3, shallow_gate=True, shallow_dim=192,
                                    spatial_gate=True, dual_shallow=True)
        if sum(p.numel() for p in self.shared.parameters()) != 9929700:
            raise RuntimeError("Unexpected shared parameter count")
        self.decoder = None
        if arm != "L":
            with torch.random.fork_rng(devices=[]):
                # CPU modules only. Do not reseed CUDA or advance the shared RNG.
                torch.random.default_generator.manual_seed(17)
                layers = []
                for cin, cout in ((48, 128), (32, 96), (24, 64), (16, 12)):
                    layers.extend([nn.Conv2d(cin, cout, 3, padding=1, bias=True), nn.PixelShuffle(2),
                                   nn.Tanh() if cout == 12 else nn.GELU()])
                self.decoder = nn.Sequential(*layers)

    def forward(self, q, shallow, shallow_early):
        z, gate = self.shared(q=q, shallow=shallow, shallow_early=shallow_early, return_gate_logits=True)
        if self.decoder is None:
            return z, gate
        if not torch.is_autocast_enabled(z.device.type):
            z = z.to(self.decoder[0].weight.dtype)
        rgb = pack_panels(*(self.decoder(x) for x in camera_panels(z.squeeze(2))))
        return rgb.to(torch.bfloat16), gate


def rgb_panels(x):
    if x.shape[-2:] != (384, 320):
        raise ValueError("Expected a 384x320 mosaic")
    return x[..., :256, :], x[..., 256:, :160], x[..., 256:, 160:]


def pixel_mask(foreground):
    if foreground.ndim != 3 or foreground.shape[-2:] != (24, 20):
        raise ValueError("Expected V3 foreground grid")
    return pack_panels(*(F.interpolate(x[:, None].float(), scale_factor=16, mode="nearest")[:, 0]
                         for x in camera_panels(foreground)))


def pixel_loss(rgb, target, foreground):
    if rgb.shape != target.shape or rgb.shape != (len(foreground), 3, 384, 320):
        raise ValueError("Unexpected RGB supervision")
    error = (rgb.float() - target.float()).square().mean(1)
    weights = 1 + 3 * pixel_mask(foreground)

    def average(e, w):
        return (e * w).sum((-2, -1)) / w.sum((-2, -1))

    views = [average(e, w) for e, w in zip(rgb_panels(error), rgb_panels(weights), strict=True)]
    return (average(error, weights).mean() + torch.stack(views).mean()) * .5


@torch.no_grad()
def save_rgb(path, rgb):
    """Write a visualization only. The policy always consumes the original floating tensor."""
    x = rgb[0].float().cpu()
    if x.shape != (3, 384, 320) or not x.isfinite().all() or x.abs().max() > 1:
        raise ValueError("Invalid bounded RGB")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(((x.permute(1, 2, 0) + 1) * 127.5).round().byte().numpy()).save(path)
    stats = {name: dict(min=float(v.min()), max=float(v.max()),
                        saturation_abs_ge_099=float((v.abs() >= .99).float().mean()))
             for name, v in zip(("all", "head", "left", "right"), (x, *rgb_panels(x)))}
    path.with_suffix(".json").write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")
    return stats
