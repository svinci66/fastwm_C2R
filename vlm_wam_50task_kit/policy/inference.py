"""Inject the locked or newly trained head into the official FastWAM image-latent entry point."""
from contextlib import ExitStack
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

from policy.encoders import validate_rgb
from policy.heads import MultiTaskHead
from policy.qwen_process import QwenProcess

HEADS = Path(__file__).resolve().parents[1] / "pretrained_heads"
CAMERAS = ("head_camera", "left_camera", "right_camera")


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_head(mode, device, checkpoint=None):
    single = mode == "M1+"
    arch = mode.removeprefix("MT-")
    if mode not in {"M1+", "MT-M1+", "MT-B0+"}:
        raise ValueError(f"Unsupported alignment head {mode}")
    if checkpoint is None:
        entry = json.loads((HEADS / "locked.json").read_text())[mode]
        path = HEADS / entry["file"]
        if file_sha256(path) != entry["sha256"]:
            raise ValueError(f"Locked checkpoint checksum differs: {path}")
    else:
        entry = None
        path = Path(checkpoint)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    config = payload.get("config", {})
    if config.get("mode", arch) != arch:
        raise ValueError(f"Checkpoint mode is incompatible with {mode}")
    head = MultiTaskHead(
        arch,
        config.get("refiner_channels", 32 if single else 64),
        config.get("ff_widths"),
        single_task=single,
        model_width=config.get("model_width", 192),
        num_blocks=config.get("num_blocks", 2),
        refiner_layers=config.get("refiner_layers", 2),
        shallow_gate=config.get("shallow_gate", False),
        shallow_dim=config.get("shallow_dim", 192),
        spatial_gate=config.get("spatial_gate", False),
        dual_shallow=config.get("dual_shallow", False),
    )
    if "v6b_recipe" in config:
        from policy.v6b import V6B_CONFIG, V6BHead
        if any(config.get(k) != v for k, v in V6B_CONFIG.items()) or mode != "MT-M1+":
            raise ValueError("Unsupported V6-B checkpoint")
        head = V6BHead(head, config["v6b_limit"])
    elif "v4_parent_sha256" in config:
        from policy.v4 import V4Head
        head = V4Head(head, config["v4_limit"])
    elif "v5_parent_sha256" in config:
        from policy.v5 import V5Head
        head = V5Head(head, config["v5_gain_limit"])
    head.load_state_dict(payload["model"], strict=True)
    if entry and (sum(p.numel() for p in head.parameters()) != entry["parameters"]
                  or payload["step"] != entry["step"]):
        raise ValueError("Locked alignment head has unexpected size or step")
    return head.to(device).eval().requires_grad_(False)


def load_fastwam(paths, device):
    repo = paths["fastwam_root"]
    os.environ["DIFFSYNTH_MODEL_BASE_PATH"] = str(paths["backbone_root"])
    os.environ["DIFFSYNTH_SKIP_DOWNLOAD"] = "true"
    sys.path[:0] = [str(repo), str(repo / "src")]
    from experiments.robotwin.fastwam_policy.deploy_policy import get_model
    options = dict(sim_cfg_name="sim_robotwin.yaml", sim_task="robotwin_uncond_3cam_384_1e-4",
                   ckpt_setting=str(paths["fastwam_checkpoint"]), dataset_stats_path=str(paths["dataset_stats"]),
                   device=str(device), seed=0, action_horizon=32, replan_steps=24, num_inference_steps=10,
                   mixed_precision="bf16", sigma_shift=None, text_cfg_scale=1.0,
                   negative_prompt="", rand_device="cpu", tiled=False)
    policy = get_model(options)
    model = policy.model.eval().requires_grad_(False)
    ckpt = torch.load(paths["fastwam_checkpoint"], map_location="cpu", weights_only=True, mmap=True)
    if ckpt.get("step") != 136320:
        raise ValueError("Expected the released step_136320.pt backbone")
    for name in ("mot", "proprio_encoder"):
        expected = getattr(model, name).state_dict()
        actual = ckpt[name]
        if expected.keys() != actual.keys() or any(v.shape != actual[k].shape for k, v in expected.items()):
            raise ValueError(f"Incomplete leaderboard checkpoint coverage for {name}")
    return policy


class FrozenPolicy:
    """Context manager for one GPU. Pre-encode a task's prompt set and release T5 before Qwen loads."""
    def __init__(self, cfg, mode, instructions, checkpoint=None, device="cuda:0"):
        self.cfg = cfg
        self.mode = mode
        self.instructions = frozenset(instructions)
        self.checkpoint = checkpoint
        self.device = torch.device(device)
        self.stack = ExitStack()
        self.qwen = None
        if not self.instructions or any(not isinstance(s, str) or not s.strip() for s in self.instructions):
            raise ValueError("Pass the nonempty official prompts used by this evaluation")

    @torch.inference_mode()
    def __enter__(self):
        if self.device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("Frozen policy inference requires a CUDA device")
        torch.cuda.set_device(self.device)
        try:
            import fcntl
            gpu_tag = os.environ.get("CUDA_VISIBLE_DEVICES", str(self.device)).replace(",", "_").replace(":", "_")
            with (Path("/tmp") / f".vlm_wam_t5_load_{gpu_tag}.lock").open("a") as lock:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
                self.policy = load_fastwam(self.cfg["paths"], self.device)
                from experiments.robotwin.fastwam_policy.deploy_policy import DEFAULT_PROMPT
                cached = {p: self.policy.model.encode_prompt(p) for p in
                          sorted({DEFAULT_PROMPT.format(task=s) for s in self.instructions})}
                self.policy.model.encode_prompt = cached.__getitem__
                self.policy.model.text_encoder = None
                gc.collect()
                torch.cuda.empty_cache()
            self.head = load_head(self.mode, self.device, self.checkpoint)
            if self.mode.endswith("M1+"):
                shallow_blocks = (5, 2) if getattr(self.head, "dual_shallow", False) else (5,)
                self.qwen = self.stack.enter_context(
                    QwenProcess(self.cfg["runtime"]["qwen_python"], self.cfg["paths"]["qwen_dir"],
                                self.device, shallow_blocks=shallow_blocks))
            return self
        except BaseException:
            self.__exit__(*sys.exc_info())
            raise

    def __exit__(self, exc_type, exc, tb):
        try:
            self.stack.__exit__(exc_type, exc, tb)
        finally:
            self.policy = self.head = self.qwen = None
            gc.collect()
            torch.cuda.empty_cache()

    @torch.inference_mode()
    def query(self, views, state, instruction):
        validate_rgb(views)
        state = np.asarray(state, dtype=np.float32)
        if instruction not in self.instructions or state.shape != (14,) or not np.isfinite(state).all():
            raise ValueError("Invalid instruction or joint state")
        obs = {"observation": {k: {"rgb": v} for k, v in zip(CAMERAS, views)},
               "joint_action": {"vector": state}}
        model = self.policy.model
        native_encode = model._encode_input_image_latents_tensor
        latents = []

        def adapted_encode(input_image, tiled=False):
            if self.qwen is None:
                z = native_encode(input_image, tiled=tiled)
                inputs = dict(z=z)
            elif getattr(self.head, "dual_shallow", False):
                top, shallow, shallow_early = self.qwen(views, instruction)
                inputs = dict(q=top.unsqueeze(0), shallow=shallow.unsqueeze(0), shallow_early=shallow_early.unsqueeze(0))
            else:
                top, shallow = self.qwen(views, instruction)
                inputs = dict(q=top.unsqueeze(0), shallow=shallow.unsqueeze(0))
            if getattr(self.head, "requires_state", False):
                from policy.v5 import normalized_states
                inputs["state"] = normalized_states(self.policy, [state])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z_hat = self.head(**inputs)
            if z_hat.shape != (1, 48, 1, 24, 20) or z_hat.dtype != torch.bfloat16 or not z_hat.isfinite().all():
                raise ValueError("Invalid alignment latent")
            latents.append(z_hat)
            return z_hat

        with patch.object(model, "_encode_input_image_latents_tensor", adapted_encode):
            actions = self.policy._infer_action_chunk(obs, instruction)
        if len(latents) != 1 or actions.shape != (32, 14) or actions.dtype != np.float32 or not np.isfinite(actions).all():
            raise ValueError("Invalid FastWAM action chunk or latent injection count")
        return latents[0], actions
