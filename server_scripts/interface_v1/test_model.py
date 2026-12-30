"""CPU tests with the real V3 head, synthetic features and a differentiable VAE stand-in."""
from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "vlm_wam_50task_kit")]

import deployment
import model
from policy.encoders import encode_wan
from policy.heads import foreground_loss


class FakeWan(nn.Module):
    """Require exactly one BF16 frame in each video. Propagate RGB gradients."""

    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(()), requires_grad=False)
        self.eval()

    def encode(self, videos, *, device, tiled, tile_size, tile_stride):
        if (str(device), tiled, tile_size, tile_stride) != ("cpu", False, (30, 52), (15, 26)):
            raise AssertionError("Incorrect Wan options")
        rgb = torch.stack(videos)
        if rgb.shape[1:] != (3, 1, 384, 320) or rgb.dtype != torch.bfloat16:
            raise AssertionError("Not a single floating frame")
        pooled = F.avg_pool2d(rgb[:, :, 0].float(), 16, 16) * self.scale
        return pooled.repeat(1, 16, 1, 1).unsqueeze(2).to(torch.bfloat16)


class InterfaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        previous = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, previous)

    def test_target_encoding_and_guardrails(self):
        views = np.random.default_rng(42).integers(256, size=(3, 240, 320, 3), dtype=np.uint8)
        vae = FakeWan()
        target = encode_wan(vae, views, "cpu")
        rgb = model.clean_rgb(views, "cpu")
        pixels = torch.stack([rgb, rgb.neg()]).requires_grad_(True)
        output = model.encode_rgb(vae, pixels)
        self.assertTrue(torch.equal(output[0], target))
        self.assertTrue(torch.equal(output[1], -target))
        with self.assertRaises(ValueError):
            model.encode_rgb(vae, pixels.float())
        with self.assertRaises(RuntimeError):
            model.encode_rgb(vae.train(), pixels)
        with self.assertRaises(RuntimeError):
            model.encode_rgb(vae.eval().requires_grad_(True), pixels)
        vae.requires_grad_(False)
        with torch.no_grad(), self.assertRaisesRegex(RuntimeError, "gradient"):
            model.encode_rgb(vae, pixels)

    def test_pixels_and_mask_boundaries(self):
        views = np.zeros((3, 240, 320, 3), dtype=np.uint8)
        for cam in range(3):
            views[cam, :, :, cam] = 255
        rgb = model.clean_rgb(views, "cpu").unsqueeze(0)
        for i, panel in enumerate(model.rgb_panels(rgb)):
            self.assertEqual(panel.shape[-2:], (256, 320) if i == 0 else (128, 160))
            self.assertTrue((panel[:, i] == 1).all())
            self.assertTrue((panel[:, (i + 1) % 3] == -1).all())
        mask = torch.zeros(1, 24, 20)
        mask[:, 15, 19], mask[:, 16, 9], mask[:, 16, 10], mask[:, 23, 19] = 1, .5, .75, 1
        expanded = model.pixel_mask(mask)
        self.assertTrue(torch.equal(expanded, mask.repeat_interleave(16, 1).repeat_interleave(16, 2)))
        self.assertEqual(expanded[0, 255, 319].item(), 1)
        self.assertEqual(expanded[0, 256, 159].item(), .5)
        self.assertEqual(expanded[0, 256, 160].item(), .75)
        self.assertEqual(expanded[0, 383, 319].item(), 1)
        # Exact agreement with the V3 weighted objective for piecewise-constant errors.
        grid = torch.arange(480).reshape(1, 24, 20) / 480
        latent = grid[:, None, None].expand(-1, 48, 1, -1, -1)
        image = grid.repeat_interleave(16, 1).repeat_interleave(16, 2)[:, None].expand(-1, 3, -1, -1)
        expected = foreground_loss(latent, torch.zeros_like(latent), mask)
        actual = model.pixel_loss(image, torch.zeros_like(image), mask)
        torch.testing.assert_close(actual, expected)
        with self.assertRaises(ValueError):
            model.pixel_mask(expanded)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.png"
            stats = model.save_rgb(path, rgb)
            self.assertEqual(json.loads(path.with_suffix(".json").read_text()), stats)
            self.assertEqual(stats["all"]["saturation_abs_ge_099"], 1.)
            with Image.open(path) as png:
                self.assertEqual(png.size, (320, 384))
                self.assertEqual(png.getpixel((159, 256)), (0, 255, 0))
                self.assertEqual(png.getpixel((160, 256)), (0, 0, 255))

    def test_shared_decoder_and_reconstruction_gradient(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(17)
            latent = model.InterfaceHead("L")
            after = torch.random.get_rng_state()
            torch.random.default_generator.manual_seed(17)
            head = model.InterfaceHead("Rz")
            self.assertTrue(torch.equal(after, torch.random.get_rng_state()))
            self.assertIsNone(latent.decoder)
            for a, b in zip(latent.shared.parameters(), head.shared.parameters(), strict=True):
                self.assertTrue(torch.equal(a, b))
            self.assertEqual(sum(p.numel() for p in head.decoder.parameters()), 98796)
            self.assertEqual(sum(p.numel() for p in head.parameters()), 10028496)
            q = torch.randn(1, 241, 2560)
            shallow = torch.randn(1, 3, 16, 20, 1024)
            early = torch.randn_like(shallow)
            calls = []
            head.decoder.register_forward_pre_hook(lambda _, args: calls.append(args[0].detach()))
            with torch.autocast("cpu", dtype=torch.bfloat16):
                with torch.no_grad():
                    z, _ = latent(q, shallow, early)
                rgb, gate = head(q, shallow, early)
            self.assertEqual([tuple(v.shape[-2:]) for v in calls], [(16, 20), (8, 10), (8, 10)])
            self.assertTrue(torch.equal(model.pack_panels(*calls), z[:, :, 0]))
            # A plain CPU forward must also handle the BF16 output of the shared
            # head when the convolution weights are still in FP32.
            with torch.no_grad():
                self.assertEqual(head(q, shallow, early)[0].dtype, torch.bfloat16)
            self.assertEqual(gate.shape, (1, 1, 24, 20))
            self.assertEqual(rgb.shape, (1, 3, 384, 320))
            self.assertEqual(rgb.dtype, torch.bfloat16)
            self.assertLessEqual(rgb.abs().max().item(), 1.)
            rgb.retain_grad()
            vae = FakeWan()
            prediction = model.encode_rgb(vae, rgb)
            foreground_loss(prediction, torch.ones_like(prediction), torch.zeros(1, 24, 20)).backward()
            for grad in (rgb.grad, head.decoder[0].weight.grad, head.decoder[-3].weight.grad,
                         head.shared.base.proj.weight.grad):
                self.assertTrue(torch.isfinite(grad).all() and grad.abs().sum() > 0)
            self.assertIsNone(vae.scale.grad)


class FakeRelease:
    def __init__(self):
        self.encoded = []
        self.model = SimpleNamespace(_encode_input_image_latents_tensor=self.native,
                                     encode_prompt=lambda text: text)
        vars(self).update(deployment.CONTROL)

    def native(self, input_image, tiled=False):
        self.encoded.append(input_image)
        return FakeWan().encode([input_image[0].unsqueeze(1)], device="cpu", tiled=tiled,
                                tile_size=(30, 52), tile_stride=(15, 26))

    def _infer_action_chunk(self, obs, instruction):
        self.obs = obs
        views = np.stack([obs["observation"][k]["rgb"] for k in deployment.CAMERAS])
        image = model.clean_rgb(views, "cpu").unsqueeze(0)
        noise = torch.randn((1, 32, 14), device="cpu", generator=torch.Generator().manual_seed(0))
        latent = self.model._encode_input_image_latents_tensor(input_image=image, tiled=False)
        return (noise[0] + latent.float().mean()).numpy()


class DeploymentTests(unittest.TestCase):
    def setUp(self):
        self.views = np.zeros((3, 240, 320, 3), dtype=np.uint8)
        self.state = np.arange(14, dtype=np.float32)
        self.obs = deployment.as_obs(self.views, self.state)
        self.release = FakeRelease()
        self.cfg = {"paths": {}}
        self.plan = {"checkpoint": "a.pt"}
        self.arms = ["N", "A", "L", "Rz", "Rp"]
        self.policy = deployment.EvaluationPolicy(self.cfg, Path("."), self.plan, self.arms, ["lift"])
        self.policy.policy = self.release
        self.policy.qwen = Mock(return_value=(torch.ones(1), torch.ones(2), torch.ones(3)))

    def call(self, arm):
        with patch.object(torch, "autocast", return_value=nullcontext()):
            return self.policy.actions(arm, self.obs, self.views, self.state, "lift")

    def test_one_injection_and_no_rgb_bypass(self):
        z = torch.full((1, 48, 1, 24, 20), 0.375, dtype=torch.bfloat16)
        rgb = torch.full((1, 3, 384, 320), 0.0625, dtype=torch.bfloat16)
        self.policy.heads = {k: Mock(return_value=v)
                             for k, v in dict(A=z, L=(z, None), Rz=(rgb, None), Rp=(rgb, None)).items()}
        initial = torch.randn(1, 32, 14, generator=torch.Generator().manual_seed(0)).numpy()
        for arm in self.arms + ["N"]:
            self.release.encoded.clear()
            self.policy.qwen.reset_mock()
            actual = self.call(arm)
            self.assertEqual(self.release.model._encode_input_image_latents_tensor, self.release.native)
            self.assertEqual(self.policy.noise_sha256, sha256(initial.tobytes()).hexdigest())
            self.assertIs(self.release.obs["joint_action"]["vector"], self.state)
            if arm == "N":
                self.assertIs(self.release.obs, self.obs)
                self.policy.qwen.assert_not_called()
                self.assertEqual(len(self.release.encoded), 1)
                np.testing.assert_array_equal(actual, initial[0] - 1.)
            else:
                self.policy.qwen.assert_called_once_with(self.views, "lift")
                args = self.policy.heads[arm].call_args.kwargs
                self.assertEqual([tuple(x.shape) for x in args.values()], [(1, 1), (1, 2), (1, 3)])
                if arm in ("Rz", "Rp"):
                    self.assertEqual(len(self.release.encoded), 1)
                    self.assertIs(self.release.encoded[0], rgb)
                    np.testing.assert_array_equal(actual, initial[0] + .0625)
                else:
                    self.assertEqual(len(self.release.encoded), 0)
                    np.testing.assert_array_equal(actual, initial[0] + .375)

    def test_no_hook_leaks_on_failure(self):
        self.policy.heads["A"] = Mock(side_effect=RuntimeError("head failed"))
        original = torch.randn
        with self.assertRaisesRegex(RuntimeError, "head failed"):
            self.call("A")
        self.assertIs(torch.randn, original)
        self.assertEqual(self.release.model._encode_input_image_latents_tensor, self.release.native)
        self.call("N")

    def test_native_measurement_never_loads_qwen_or_heads(self):
        module = "experiments.robotwin.fastwam_policy.deploy_policy"
        with TemporaryDirectory() as tmp, patch.dict(sys.modules, {module: SimpleNamespace(DEFAULT_PROMPT="{task}")}), \
             patch.object(deployment, "load_fastwam", return_value=self.release), \
             patch.object(deployment, "load_head") as a, patch.object(deployment, "QwenProcess") as q, \
             patch.object(deployment, "load_trained") as trained, patch.object(torch.cuda, "set_device"), \
             patch.object(deployment, "Path", side_effect=lambda p: Path(tmp) / Path(p).name):
            with deployment.EvaluationPolicy(self.cfg, Path(tmp), self.plan, ["N"], ["lift"], timing=True) as p:
                self.assertIsNone(p.qwen)
                self.assertFalse(p.heads)
                a.assert_not_called()
                q.assert_not_called()
                trained.assert_not_called()


if __name__ == "__main__":
    unittest.main()
