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
from policy.qwen_process import QwenProcess, shapes_for_blocks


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
    def __init__(self, paths, python, mode, device, identity, cache_dir, dual_shallow=False, *, vae=None):
        super().__init__()
        self.mode, self.device = mode, device
        self.cache = cache_dir
        self.dual_shallow = bool(dual_shallow and mode == "M1+")
        self.shallow_blocks = (5, 2) if self.dual_shallow else (5,)
        self.qwen_shapes = shapes_for_blocks(self.shallow_blocks)
        self.mem_clean = os.environ.get("VLM_WAM_MEM_CLEAN_CACHE", "0") == "1"
        self.qwen_batch = max(1, int(os.environ.get("VLM_WAM_QWEN_BATCH", "1")))
        self._clean_ram = {}
        self.counts = dict(vae_clean_forwards=0, vae_aug_forwards=0, cache_hits=0)
        self.qwen = None
        self.vae = vae if vae is not None else load_vae(paths["fastwam_root"], paths["vae_path"], device)
        if any(p.requires_grad for p in self.vae.parameters()):
            raise RuntimeError("The Wan VAE must be frozen")
        if mode == "M1+":
            self.qwen = self.enter_context(QwenProcess(python, paths["qwen_dir"], device, shallow_blocks=self.shallow_blocks))
        # Include preprocessing, model identity and effective numerical runtime in cache namespaces.
        id_payload = dict(assets=identity, torch=str(torch.__version__), pillow=pillow_version,
            vae_implementation=file_digest(inspect.getfile(type(self.vae))),
            device=torch.cuda.get_device_name(device), encoder=file_digest(Path(__file__).parents[1] / "policy" / "encoders.py"),
            qwen_runtime={k: self.qwen.metrics[k] for k in ("torch", "transformers")} if self.qwen else None)
        if self.dual_shallow:
            id_payload["shallow_blocks"] = list(self.shallow_blocks)
        self.identity = digest_object(id_payload)

    def cached(self, name, image, prompt, compute):
        if self.cache is None:
            return compute()
        key = hashlib.sha256(np.ascontiguousarray(image)).hexdigest()
        key = digest_object((self.identity, name, key, prompt))
        dest = Path(self.cache) / key[:2] / (key + ".npz")
        shapes = self.qwen_shapes if name == "qwen" else ((48, 1, 24, 20),)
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
        if not augmented and self.mem_clean:
            mkey = hashlib.blake2b(np.ascontiguousarray(image), digest_size=16).digest()
            hit = self._clean_ram.get(mkey)
            if hit is not None:
                self.counts["cache_hits"] += 1
                return hit.to(self.device, non_blocking=True)
            z = self.cached("wan", image, None, lambda: self._encode_wan_counted(image, False))[0]
            self._clean_ram[mkey] = z.detach().cpu()
            return z
        return self.cached("wan", image, None, lambda: self._encode_wan_counted(image, augmented))[0]

    def _encode_wan_counted(self, image, augmented):
        self.counts["vae_aug_forwards" if augmented else "vae_clean_forwards"] += 1
        return (encode_wan(self.vae, image, self.device),)

    def _qwen_batch_cached(self, pairs):
        if self.qwen_batch <= 1:
            return [self.cached("qwen", v, p, lambda v=v, p=p: self.qwen(v, p)) for v, p in pairs]
        results = [None] * len(pairs)
        misses = []
        for idx, (views, prompt) in enumerate(pairs):
            if self.cache is not None:
                key = digest_object((self.identity, "qwen", hashlib.sha256(np.ascontiguousarray(views)).hexdigest(), prompt))
                dest = Path(self.cache) / key[:2] / (key + ".npz")
                if dest.is_file():
                    with np.load(dest, allow_pickle=False) as data:
                        values = [data[str(i)] for i in range(len(self.qwen_shapes))]
                    for bits, shape in zip(values, self.qwen_shapes, strict=True):
                        if bits.dtype != np.uint16 or bits.shape != shape:
                            raise ValueError(f"Invalid cached tensor: {dest.name}")
                    self.counts["cache_hits"] += 1
                    results[idx] = tuple(torch.from_numpy(v).view(torch.bfloat16).to(self.device) for v in values)
                    continue
                misses.append((idx, views, prompt, dest))
            else:
                misses.append((idx, views, prompt, None))
        for start in range(0, len(misses), self.qwen_batch):
            chunk = misses[start:start + self.qwen_batch]
            outs = self.qwen.call_batch([(v, p) for _, v, p, _ in chunk])
            for (idx, _, _, dest), tensors in zip(chunk, outs, strict=True):
                if dest is not None:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with tempfile.NamedTemporaryFile(dir=dest.parent, suffix=".tmp", delete=False) as tmp:
                        try:
                            np.savez(tmp, **{str(i): t.contiguous().view(torch.uint16).cpu().numpy() for i, t in enumerate(tensors)})
                            tmp.flush()
                            os.replace(tmp.name, dest)
                        finally:
                            Path(tmp.name).unlink(missing_ok=True)
                results[idx] = tensors
        return results

    def batch(self, samples):
        targets, masks, inputs, details, early_details = [], [], [], [], []
        with torch.no_grad():
            for sample in samples:
                target = self.latent(sample["clean"])
                targets.append(target)
                masks.append(torch.from_numpy(sample["foreground"]))
            if self.qwen is not None:
                pairs = [(s["views"], s["instruction"]) for s in samples]
                for feats in self._qwen_batch_cached(pairs):
                    inputs.append(feats[0])
                    details.append(feats[1])
                    if self.dual_shallow:
                        early_details.append(feats[2])
            else:
                for sample, target in zip(samples, targets, strict=True):
                    inputs.append(self.latent(sample["views"], augmented=True) if sample["variant"] else target)
            if details:
                frozen = {"q": torch.stack(inputs), "shallow": torch.stack(details)}
                if early_details:
                    frozen["shallow_early"] = torch.stack(early_details)
            else:
                frozen = {"z": torch.stack(inputs)}
            return frozen, torch.stack(targets), torch.stack(masks).to(self.device)
