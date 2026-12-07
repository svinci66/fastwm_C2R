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
    def __init__(self, qwen_dir, device):
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        self.device = torch.device(device)
        self.processor = AutoProcessor.from_pretrained(qwen_dir, local_files_only=True)
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            qwen_dir, dtype=torch.bfloat16, attn_implementation="sdpa",
            device_map={"": str(self.device)}, local_files_only=True).eval().requires_grad_(False)
        self.pending = None
        self.hook = self.model.model.visual.blocks[5].register_forward_hook(self._capture)

    def _capture(self, module, inputs, output):
        if self.pending is not None:
            raise RuntimeError("Duplicate Qwen visual forward")
        self.pending = output.detach()

    @torch.inference_mode()
    def __call__(self, views, instruction):
        validate_rgb(views)
        content = [{"type": "text", "text": "Task: " + instruction}]
        for camera, view in zip(("Head", "Left wrist", "Right wrist"), views):
            content.extend([{"type": "text", "text": f"\n{camera} camera:\n"},
                            {"type": "image", "image": Image.fromarray(view)}])
        content.append({"type": "text", "text": "\nObserve the target and both robot arms."})
        inputs = self.processor.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt", do_convert_rgb=False)
        ids = inputs.input_ids[0]
        indices = (ids == self.model.config.image_token_id).nonzero(as_tuple=True)[0]
        if inputs.image_grid_thw.tolist() != [[1, 16, 20]]*3 or len(indices) != 240 or not inputs.attention_mask.all():
            raise ValueError("Unexpected Qwen visual token layout")
        keep = torch.cat((indices, ids.new_tensor([len(ids)-1]))).to(self.device)
        try:
            top = self.model.model(**inputs.to(self.device), use_cache=False, return_dict=True).last_hidden_state
            if self.pending is None or self.pending.shape != (960, 1024):
                raise ValueError("Unexpected Qwen block 6 output")
            packed = self.pending.reshape(3, 8, 10, 2, 2, 1024)
            shallow = packed.permute(0, 1, 3, 2, 4, 5).reshape(3, 16, 20, 1024)
            return top[0].index_select(0, keep), shallow
        finally:
            self.pending = None

    def close(self):
        self.hook.remove()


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
