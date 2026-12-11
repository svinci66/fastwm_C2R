"""Frozen feature producers used by both streaming training and deployment."""
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch


def validate_rgb(views):
    if views.shape != (3, 240, 320, 3) or views.dtype != np.uint8:
        raise ValueError("Expected 3 x 240 x 320 x 3 uint8 RGB in head/left/right camera order")


class FrozenQwen:
    def __init__(self, qwen_dir, device, shallow_blocks=(5,)):
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        self.device = torch.device(device)
        self.shallow_blocks = tuple(int(i) for i in shallow_blocks)
        if not self.shallow_blocks or len(set(self.shallow_blocks)) != len(self.shallow_blocks):
            raise ValueError(f"Invalid shallow_blocks: {shallow_blocks}")
        self.processor = AutoProcessor.from_pretrained(qwen_dir, local_files_only=True)
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            qwen_dir, dtype=torch.bfloat16, attn_implementation="sdpa",
            device_map={"": str(self.device)}, local_files_only=True).eval().requires_grad_(False)
        self._pending = {}
        self.hooks = []
        for idx in self.shallow_blocks:
            def _make_capture(block_idx):
                def _capture(module, inputs, output):
                    if block_idx in self._pending:
                        raise RuntimeError(f"Duplicate Qwen visual forward on block {block_idx}")
                    self._pending[block_idx] = output.detach()
                return _capture
            self.hooks.append(self.model.model.visual.blocks[idx].register_forward_hook(_make_capture(idx)))

    def _messages(self, views, instruction):
        validate_rgb(views)
        content = [{"type": "text", "text": "Task: " + instruction}]
        for camera, view in zip(("Head", "Left wrist", "Right wrist"), views):
            content.extend([{"type": "text", "text": f"\n{camera} camera:\n"},
                            {"type": "image", "image": Image.fromarray(view)}])
        content.append({"type": "text", "text": "\nObserve the target and both robot arms."})
        return [{"role": "user", "content": content}]

    @torch.inference_mode()
    def __call__(self, views, instruction):
        inputs = self.processor.apply_chat_template(
            self._messages(views, instruction), tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt", do_convert_rgb=False)
        ids = inputs.input_ids[0]
        indices = (ids == self.model.config.image_token_id).nonzero(as_tuple=True)[0]
        if inputs.image_grid_thw.tolist() != [[1, 16, 20]]*3 or len(indices) != 240 or not inputs.attention_mask.all():
            raise ValueError("Unexpected Qwen visual token layout")
        keep = torch.cat((indices, ids.new_tensor([len(ids)-1]))).to(self.device)
        try:
            top = self.model.model(**inputs.to(self.device), use_cache=False, return_dict=True).last_hidden_state
            shallows = []
            for idx in self.shallow_blocks:
                raw = self._pending.get(idx)
                if raw is None or raw.shape != (960, 1024):
                    raise ValueError(f"Unexpected Qwen visual block {idx} output")
                packed = raw.reshape(3, 8, 10, 2, 2, 1024)
                shallows.append(packed.permute(0, 1, 3, 2, 4, 5).reshape(3, 16, 20, 1024))
            return (top[0].index_select(0, keep), *shallows)
        finally:
            self._pending.clear()

    @torch.inference_mode()
    def call_batch(self, items):
        if len(items) == 1:
            return [self(*items[0])]
        tok = self.processor.tokenizer
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        prev_side = tok.padding_side
        tok.padding_side = "left"
        try:
            convs = [self._messages(v, instr) for v, instr in items]
            inputs = self.processor.apply_chat_template(
                convs, tokenize=True, add_generation_prompt=True, padding=True,
                return_dict=True, return_tensors="pt", do_convert_rgb=False)
        finally:
            tok.padding_side = prev_side
        bsz = len(items)
        if inputs.image_grid_thw.tolist() != [[1, 16, 20]] * (3 * bsz):
            raise ValueError("Unexpected batched Qwen visual token layout")
        keeps = []
        for b in range(bsz):
            ids = inputs.input_ids[b]
            mask = inputs.attention_mask[b]
            real = mask.nonzero(as_tuple=True)[0]
            if len(real) == 0:
                raise ValueError("Empty attention mask in batched Qwen input")
            last_idx = int(real[-1])
            indices = ((ids == self.model.config.image_token_id) & (mask == 1)).nonzero(as_tuple=True)[0]
            if len(indices) != 240:
                raise ValueError(f"Expected 240 visual tokens for item {b}, got {len(indices)}")
            keeps.append(torch.cat((indices, ids.new_tensor([last_idx]))).to(self.device))
        try:
            top = self.model.model(**inputs.to(self.device), use_cache=False, return_dict=True).last_hidden_state
            shallows_by_block = []
            for idx in self.shallow_blocks:
                raw = self._pending.get(idx)
                if raw is None or raw.shape != (bsz * 960, 1024):
                    raise ValueError(f"Unexpected batched Qwen visual block {idx} output: {None if raw is None else tuple(raw.shape)}")
                packed = raw.reshape(bsz, 3, 8, 10, 2, 2, 1024)
                shallows_by_block.append(packed.permute(0, 1, 2, 4, 3, 5, 6).reshape(bsz, 3, 16, 20, 1024))
            return [(top[b].index_select(0, keeps[b]), *(sh[b] for sh in shallows_by_block)) for b in range(bsz)]
        finally:
            self._pending.clear()

    def close(self):
        for h in self.hooks:
            h.remove()


def load_vae(fastwam_root, vae_path, device):
    repo = Path(fastwam_root)
    sys.path[:0] = [str(repo), str(repo / "src")]
    from fastwam.models.wan22.helpers.loader import _load_registered_model
    return _load_registered_model(str(vae_path), "wan_video_vae", torch.bfloat16, str(device)).eval().requires_grad_(False)


@torch.inference_mode()
def encode_wan(vae, views, device):
    validate_rgb(views)
    frames = [np.asarray(Image.fromarray(v).resize(size, Image.Resampling.BILINEAR))
              for v, size in zip(views, [(320, 256), (160, 128), (160, 128)])]
    mosaic = np.concatenate((frames[0], np.concatenate(frames[1:], axis=1)), axis=0)
    pixels = torch.from_numpy(mosaic).permute(2, 0, 1).to(device, dtype=torch.bfloat16)
    pixels = pixels * (2.0 / 255.0) - 1.0
    return vae.encode([pixels.unsqueeze(1)], device=str(device), tiled=False,
                      tile_size=(30, 52), tile_stride=(15, 26))[0]
