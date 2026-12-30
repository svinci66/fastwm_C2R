"""Frozen Fast-WAM. Only the non-native arms replace the visual entry for a single query."""
import contextlib
import fcntl
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
import torch

from policy.encoders import validate_rgb
from policy.inference import CAMERAS, FrozenPolicy, file_sha256, load_fastwam, load_head
from policy.qwen_process import QwenProcess
from model import InterfaceHead, clean_rgb, encode_rgb, save_rgb

CONTROL = dict(seed=0, rand_device="cpu", action_horizon=32, replan_steps=24, num_inference_steps=10,
               tiled=False, text_cfg_scale=1.0)


def checkpoint(out, arm):
    return out / "training" / arm / "checkpoints/step_010350.pt"


def load_trained(out, arm, device):
    path = checkpoint(out, arm)
    sha = json.loads((out / "weights" / f"{arm}.json").read_text())["sha256"]
    if file_sha256(path) != sha:
        raise ValueError(f"Changed {arm} checkpoint")
    obj = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if obj["step"] != 10350 or obj["arm"] != arm:
        raise ValueError(f"Wrong {arm} checkpoint or step")
    head = InterfaceHead(arm)
    head.load_state_dict(obj["model"], strict=True)
    return head.to(device).eval().requires_grad_(False)


def as_obs(views, state):
    return {"observation": {k: {"rgb": v} for k, v in zip(CAMERAS, views, strict=True)},
            "joint_action": {"vector": state}}


class EvaluationPolicy(FrozenPolicy):
    def __init__(self, cfg, out, plan, arms, instructions, *, timing=False):
        super().__init__(cfg, "MT-M1+", instructions, Path(plan["checkpoint"]))
        self.out, self.plan, self.arms = out, plan, arms
        self.timing = timing
        self.noise_sha256 = None
        self.heads = {}
        self.rgb = None
        self.stages = {}

    @torch.inference_mode()
    def __enter__(self):
        # Same release options and one cached prompt set as FrozenPolicy. Never
        # instantiate the head or Qwen for an isolated native measurement.
        torch.cuda.set_device(self.device)
        try:
            gpu = os.environ.get("CUDA_VISIBLE_DEVICES", str(self.device)).replace(",", "_").replace(":", "_")
            with Path(f"/tmp/.vlm_wam_t5_load_{gpu}.lock").open("a") as f:
                fcntl.flock(f, fcntl.LOCK_EX)
                self.policy = load_fastwam(self.cfg["paths"], self.device)
                if any(getattr(self.policy, k) != v for k, v in CONTROL.items()):
                    raise ValueError("Incorrect released Fast-WAM settings")
                from experiments.robotwin.fastwam_policy.deploy_policy import DEFAULT_PROMPT
                prompts = sorted({DEFAULT_PROMPT.format(task=s) for s in self.instructions})
                model = self.policy.model
                cached = {s: model.encode_prompt(s) for s in prompts}
                model.encode_prompt = cached.__getitem__
                model.text_encoder = None
                gc.collect()
                torch.cuda.empty_cache()
            for arm in self.arms:
                if arm == "A":
                    self.head = load_head("MT-M1+", self.device, self.checkpoint)
                    self.heads[arm] = self.head
                elif arm != "N":
                    self.heads[arm] = load_trained(self.out, arm, self.device)
            if self.heads:
                q = QwenProcess(self.cfg["runtime"]["qwen_python"], self.cfg["paths"]["qwen_dir"],
                                self.device, shallow_blocks=(5, 2))
                if self.timing:
                    q.command[1:3] = [str(Path(__file__).with_name("timed_qwen.py"))]
                self.qwen = self.stack.enter_context(q)
            return self
        except BaseException:
            self.__exit__(*sys.exc_info())
            raise

    def __exit__(self, *args):
        self.heads.clear()
        self.rgb = None
        super().__exit__(*args)

    @contextlib.contextmanager
    def phase(self, name):
        if not self.timing:
            yield
            return
        torch.cuda.synchronize()
        started = time.perf_counter()
        yield
        torch.cuda.synchronize()
        self.stages[name] = 1000 * (time.perf_counter() - started)

    @torch.inference_mode()
    def query(self, views, state, instruction, arm="A"):
        validate_rgb(views)
        if (instruction not in self.instructions or state.shape != (14,) or not np.isfinite(state).all()
                or arm not in self.heads):
            raise ValueError("Invalid query")
        model = self.policy.model
        native = model._encode_input_image_latents_tensor
        latents = []

        def adapted(input_image, tiled=False):
            if tiled or latents:
                raise RuntimeError("Unexpected Fast-WAM encoder invocation")
            with self.phase("qwen_ipc_ms"):
                features = self.qwen(views, instruction)
                args = dict(zip(("q", "shallow", "shallow_early"), [x[None] for x in features], strict=True))
            with self.phase("head_ms"), torch.autocast("cuda", dtype=torch.bfloat16):
                head = self.heads[arm]
                prediction = head(**args) if arm == "A" else head(**args)[0]
            if arm in ("Rz", "Rp"):
                # Saved bound method. No recursion or path from hidden features to the policy.
                self.rgb = prediction
                with self.phase("wan_ms"):
                    latent = native(input_image=prediction, tiled=False)
            else:
                latent = prediction
            if (latent.shape != (1, 48, 1, 24, 20) or latent.dtype != torch.bfloat16
                    or not latent.isfinite().all()):
                raise ValueError("Invalid visual condition")
            latents.append(latent)
            return latent

        with patch.object(model, "_encode_input_image_latents_tensor", adapted):
            actions = self.policy._infer_action_chunk(as_obs(views, state), instruction)
        if len(latents) != 1:
            raise RuntimeError("No visual injection")
        return latents[0], actions

    @torch.inference_mode()
    def actions(self, arm, obs, views, state, instruction):
        if arm not in self.arms:
            raise ValueError(arm)
        self.stages, self.rgb = {}, None
        noise = []
        randn = torch.randn

        def observe_noise(*args, **kwargs):
            result = randn(*args, **kwargs)
            if result.shape == (1, 32, 14):
                if result.device.type != "cpu" or result.dtype != torch.float32:
                    raise ValueError("Unexpected noise device or precision")
                noise.append(hashlib.sha256(result.numpy().tobytes()).hexdigest())
            return result

        with patch.object(torch, "randn", observe_noise):
            if arm == "N":
                actions = self.policy._infer_action_chunk(obs, instruction)
            else:
                _, actions = self.query(views, state, instruction, arm)
        if (len(noise) != 1 or actions.shape != (32, 14) or actions.dtype != np.float32
                or not np.isfinite(actions).all()):
            raise RuntimeError("Expected one realized CPU noise tensor and a valid action chunk")
        self.noise_sha256 = noise[0]
        return actions

    @torch.inference_mode()
    def regression(self, views, state, text):
        """Smoke only. Compare with calls that have no instrumentation."""
        obs = as_obs(views, state)
        model = self.policy.model
        pixels = self.policy._build_robotwin_image_tensor(obs)
        if not torch.equal(pixels[0], clean_rgb(views, self.device)):
            raise ValueError("Released preprocessing differs")
        native = model._encode_input_image_latents_tensor
        reference = native(pixels, tiled=False)
        if not torch.equal(reference, encode_rgb(model.vae, pixels)):
            raise ValueError("Training and native encoding differ")
        result = {}
        for arm in ("N", "A"):
            self.policy.reset()
            expected = (self.policy._infer_action_chunk(obs, text) if arm == "N"
                        else super().query(views, state, text)[1])
            self.policy.reset()
            actual = self.actions(arm, obs, views, state, text)
            if not np.array_equal(expected, actual) or model._encode_input_image_latents_tensor != native:
                raise ValueError(f"{arm} differs from original implementation")
            result[arm] = hashlib.sha256(actual.tobytes()).hexdigest()
        return result
