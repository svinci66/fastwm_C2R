"""Distil Clean, normalized FastWAM actions through a frozen, differentiable student path."""
from functools import lru_cache
import hashlib
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from policy.inference import CAMERAS

HORIZON, EXECUTED, DENOISE = 32, 24, 10
ARMS = (0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12)
GRIPPERS = (6, 13)


def action_loss(student, teacher):
    if student.shape != (HORIZON, 14) or teacher.shape != student.shape or teacher.requires_grad:
        raise ValueError("Expected two [32,14] chunks and a detached teacher")
    error = F.smooth_l1_loss(student[:EXECUTED].float(), teacher[:EXECUTED].float(),
                             beta=0.1, reduction="none")
    return 0.75 * error[:, ARMS].mean() + 0.25 * error[:, GRIPPERS].mean()


def predict_chunk(model, latent, context, mask):
    """Reproduce infer_action without its no_grad decorators or final detach.

    Context already contains the proprioception token. The same CPU noise sequence
    and video K/V cache are used for all ten denoising steps, as in deployment.
    """
    noise = torch.randn((1, HORIZON, 14), generator=torch.Generator(device="cpu").manual_seed(0),
                        device="cpu", dtype=torch.float32)
    x = noise.to(device=model.device, dtype=model.torch_dtype)
    video = model.video_expert.pre_dit(
        x=latent, timestep=latent.new_zeros(1), context=context, context_mask=mask, action=None,
        fuse_vae_embedding_in_latents=bool(getattr(model.video_expert, "fuse_vae_embedding_in_latents", False)))
    n = video["tokens"].shape[1]
    attention = model._build_mot_attention_mask(
        video_seq_len=n, action_seq_len=HORIZON,
        video_tokens_per_frame=int(video["meta"]["tokens_per_frame"]), device=latent.device)
    cache = model.mot.prefill_video_cache(
        video_tokens=video["tokens"], video_freqs=video["freqs"], video_t_mod=video["t_mod"],
        video_context_payload={"context": video["context"], "mask": video["context_mask"]},
        video_attention_mask=attention[:n, :n])
    scheduler = model.infer_action_scheduler
    steps, deltas = scheduler.build_inference_schedule(
        num_inference_steps=DENOISE, device=model.device, dtype=x.dtype, shift_override=None)
    if len(steps) != DENOISE:
        raise RuntimeError("Incompatible FastWAM schedule")
    for t, delta in zip(steps, deltas, strict=True):
        action = model.action_expert.pre_dit(
            action_tokens=x, timestep=t.unsqueeze(0).to(x), context=context, context_mask=mask)
        out = model.mot.forward_action_with_video_cache(
            action_tokens=action["tokens"], action_freqs=action["freqs"], action_t_mod=action["t_mod"],
            action_context_payload={"context": action["context"], "mask": action["context_mask"]},
            video_kv_cache=cache, attention_mask=attention, video_seq_len=n)
        x = scheduler.step(model.action_expert.post_dit(out, action), delta, x)
    return x[0].float()


def clean_key(sample):
    # A cache lives for one frozen model and one inference config, in this process only.
    pixels = hashlib.sha256(np.ascontiguousarray(sample["clean"])).digest()
    return pixels, np.asarray(sample["state"], dtype=np.float32).tobytes(), sample["instruction"]


class ActionSupervisor:
    def __init__(self, policy):
        from experiments.robotwin.fastwam_policy.deploy_policy import DEFAULT_PROMPT

        self.policy = policy
        self.model = policy.model
        if self.model.training or any(p.requires_grad for p in self.model.parameters()):
            raise ValueError("Freeze FastWAM, including its VAE and text encoder")
        self.prompt = DEFAULT_PROMPT
        self.context_for = lru_cache(maxsize=256)(self._encode_text)
        self.targets = {}
        self.hits = self.misses = 0

    @torch.no_grad()
    def _encode_text(self, instruction):
        features = self.model.encode_prompt(self.prompt.format(task=instruction))
        return tuple(t.detach().cpu() for t in features)

    @torch.no_grad()
    def verify(self, sample, latent, state, text, student, teacher):
        """Compare both full chunks to native inference with the original Clean image."""
        obs = {"observation": {key: {"rgb": v} for key, v in zip(CAMERAS, sample["clean"], strict=True)}}
        image = self.policy._build_robotwin_image_tensor(obs)
        kwargs = dict(prompt=None, input_image=image, action_horizon=HORIZON, proprio=state,
                      context=text[0], context_mask=text[1], num_inference_steps=DENOISE,
                      seed=0, rand_device="cpu", tiled=False)
        reference = self.model.infer_action(**kwargs)["action"]
        with patch.object(self.model, "_encode_input_image_latents_tensor", return_value=latent.detach()):
            injected = self.model.infer_action(**kwargs)["action"]
        errors = dict(teacher=float((teacher.cpu() - reference).abs().max()),
                      student=float((student.cpu() - injected).abs().max()))
        if any(value != 0 for value in errors.values()):
            raise RuntimeError(f"FastWAM native action parity failed (max abs): {errors}")
        return errors

    def evaluate(self, sample, clean_latent, latent, state, *, check=False):
        """Compute one action loss; only latent may carry gradients."""
        with torch.no_grad():
            text = tuple(t.to(self.model.device) for t in self.context_for(sample["instruction"]))
            context, mask = self.model._append_proprio_to_context(
                context=text[0], context_mask=text[1], proprio=state)
            key = clean_key(sample)
            if key in self.targets:
                teacher = self.targets[key].to(self.model.device)
                self.hits += 1
            else:
                teacher = predict_chunk(self.model, clean_latent, context, mask)
                self.targets[key] = teacher.cpu()
                self.misses += 1
        student = predict_chunk(self.model, latent, context, mask)
        if not student.requires_grad:
            raise RuntimeError("Student action path detached")
        parity = self.verify(sample, latent, state, text, student, teacher) if check else None
        return action_loss(student, teacher), parity
