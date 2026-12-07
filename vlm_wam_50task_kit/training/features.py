"""Compute frozen targets and inputs online; optionally memoize exact encoder outputs on shared disk."""
from contextlib import ExitStack
import hashlib
import inspect
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import torch
from PIL import __version__ as pillow_version

from policy.encoders import encode_wan, load_vae
from policy.qwen_process import FEATURE_SHAPES, QwenProcess


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def digest_object(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


def asset_digests(paths, mode):
    result = {"vae": file_digest(paths["vae_path"])}
    if mode == "M1+":
        qwen = paths["qwen_dir"]
        files = sorted(p for p in qwen.iterdir() if p.suffix in (".json", ".txt", ".safetensors", ".jinja", ".model"))
        if not any(p.suffix == ".safetensors" for p in files):
            raise ValueError("Missing Qwen weight shards")
        result["qwen"] = digest_object({p.name: file_digest(p) for p in files})
    return result


class FrozenFeatures(ExitStack):
    def __init__(self, paths, python, mode, device, identity, cache_dir):
        super().__init__()
        self.mode, self.device = mode, device
        self.cache = cache_dir
        self.counts = dict(vae_clean_forwards=0, vae_aug_forwards=0, cache_hits=0)
        self.qwen = None
        self.vae = load_vae(paths["fastwam_root"], paths["vae_path"], device)
        if any(p.requires_grad for p in self.vae.parameters()):
            raise RuntimeError("The Wan VAE must be frozen")
        if mode == "M1+":
            self.qwen = self.enter_context(QwenProcess(python, paths["qwen_dir"], device))
        # Include preprocessing, model identity and effective numerical runtime in cache namespaces.
        self.identity = digest_object(dict(assets=identity, torch=str(torch.__version__), pillow=pillow_version,
            vae_implementation=file_digest(inspect.getfile(type(self.vae))),
            device=torch.cuda.get_device_name(device), encoder=file_digest(Path(__file__).parents[1] / "policy" / "encoders.py"),
            qwen_runtime={k: self.qwen.metrics[k] for k in ("torch", "transformers")} if self.qwen else None))

    def cached(self, name, image, prompt, compute):
        if self.cache is None:
            return compute()
        key = hashlib.sha256(np.ascontiguousarray(image)).hexdigest()
        key = digest_object((self.identity, name, key, prompt))
        dest = Path(self.cache) / key[:2] / (key + ".npz")
        shapes = FEATURE_SHAPES if name == "qwen" else ((48, 1, 24, 20),)
        if dest.is_file():
            with np.load(dest, allow_pickle=False) as data:
                values = [data[str(i)] for i in range(len(shapes))]
            for bits, shape in zip(values, shapes, strict=True):
                if bits.dtype != np.uint16 or bits.shape != shape:
                    raise ValueError(f"Invalid cached tensor: {dest.name}")
            self.counts["cache_hits"] += 1
            return tuple(torch.from_numpy(v).view(torch.bfloat16).to(self.device) for v in values)
        tensors = compute()
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=dest.parent, suffix=".tmp", delete=False) as tmp:
            try:
                np.savez(tmp, **{str(i): t.contiguous().view(torch.uint16).cpu().numpy() for i, t in enumerate(tensors)})
                tmp.flush()
                os.replace(tmp.name, dest)
            finally:
                Path(tmp.name).unlink(missing_ok=True)
        return tensors

    def latent(self, image, *, augmented=False):
        def compute():
            self.counts["vae_aug_forwards" if augmented else "vae_clean_forwards"] += 1
            return (encode_wan(self.vae, image, self.device),)
        return self.cached("wan", image, None, compute)[0]

    def batch(self, samples):
        targets, masks, inputs, details = [], [], [], []
        with torch.no_grad():
            for sample in samples:
                target = self.latent(sample["clean"])
                targets.append(target)
                masks.append(torch.from_numpy(sample["foreground"]))
                views, prompt = sample["views"], sample["instruction"]
                if self.qwen is not None:
                    q, shallow = self.cached("qwen", views, prompt, lambda: self.qwen(views, prompt))
                    inputs.append(q)
                    details.append(shallow)
                else:
                    inputs.append(self.latent(views, augmented=True) if sample["variant"] else target)
            frozen = {"q": torch.stack(inputs), "shallow": torch.stack(details)} if details else {"z": torch.stack(inputs)}
            return frozen, torch.stack(targets), torch.stack(masks).to(self.device)
