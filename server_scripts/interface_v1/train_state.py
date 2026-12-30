"""Exact restart and ordered observations for the three independent interface fits."""
from collections import Counter
import hashlib
import json
import time

import numpy as np
import torch

from training.features import digest_object, file_digest
from training.stream import CleanStream
from train_ddp import write_json


class TrackedStream(CleanStream):
    """Bind both the V3 sampler coordinates and the actual post-augmentation bytes."""
    def __getitem__(self, item):
        sample = super().__getitem__(item)
        row = self.rows[item[0]]
        identity = (item, row["file_sha256"], row["task"], sample["instruction"])
        h = hashlib.sha256(bytes.fromhex(digest_object(identity)))
        for k in ("views", "clean", "foreground"):
            h.update(np.ascontiguousarray(sample[k]))
        sample["digest"] = h.hexdigest()
        sample["task"] = row["task"]
        return sample


def advance(state, samples):
    h = hashlib.sha256(bytes.fromhex(state["digest"]))
    counts = Counter(state["counts"])
    identities = Counter(state["identity_by_task"])
    for s in samples:
        h.update(bytes.fromhex(s["digest"]))
        counts[s["task"]] += 1
        if s["variant"] == 0:
            identities[s["task"]] += 1
    return dict(digest=h.hexdigest(), counts=dict(counts), identity_by_task=dict(identities))


def empty_stream():
    return dict(digest="00" * 32, counts={}, identity_by_task={})


def summary(states, tasks, step):
    counts = sum((Counter(s["counts"]) for s in states), Counter())
    identities = sum((Counter(s["identity_by_task"]) for s in states), Counter())
    identity = sum(identities.values())
    if (set(counts) - set(tasks) or sum(counts.values()) != 64 * step or identity != 16 * step
            or (step == 10350 and (counts != Counter(dict.fromkeys(tasks, 14400))
                                   or identities != Counter(dict.fromkeys(tasks, 3600))))):
        raise ValueError(f"Distributed sample counts changed at step {step}")
    return dict(step=step, counts=dict(counts), identity_by_task=dict(identities), identity=identity,
                augmented=48 * step,
                ordered_inputs_sha256=digest_object(states))


def verify_trace(out, arm, trace):
    """A trace is evidence only. It never supplies an input, target or prediction."""
    name = f"trace/{trace['step']:06}.json"
    if arm != "L" and json.loads((out.parent / "L" / name).read_text()) != trace:
        raise ValueError(f"{arm} sampler or augmentation differs from L at {trace['step']}")
    dest = out / name
    dest.parent.mkdir(exist_ok=True)
    if dest.exists():
        if json.loads(dest.read_text()) != trace:
            raise ValueError(f"Replay disagrees with the original stream at {dest}")
    else:
        write_json(dest, trace)


def checkpoint(out, config, step, head, ema, optimizer, states):
    """Keep the previous committed recovery until the new pointer is published."""
    final = step == config["steps"]
    latest = out / "latest.json"
    previous = json.loads(latest.read_text()) if latest.exists() else {}
    if step <= previous.get("step", 0):
        raise FileExistsError(f"Refusing to regress {latest}")
    path = (out / "checkpoints" / f"step_{step:06}.pt" if final else
            out / ("recovery1.pt" if previous.get("file") == "recovery0.pt" else "recovery0.pt"))
    path.parent.mkdir(exist_ok=True)
    # If the job died after producing the final file but before publishing the pointer,
    # preserve that orphan separately instead of overwriting it.
    if final and path.exists():
        path.rename(path.with_name(f"unpublished_{time.time_ns()}.pt"))
    payload = dict(arm=config["arm"], step=step, model=ema.state_dict(), raw_model=head.state_dict(),
                   optimizer=optimizer.state_dict(), config=config, rank_states=states)
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)
    info = dict(step=step, file=path.relative_to(out).as_posix(), sha256=file_digest(path))
    write_json(latest, info)
    return info


def restore(out, config, head, ema, optimizer, rank):
    latest = out / "latest.json"
    if not latest.exists():
        if (out / "summary.json").exists():
            raise ValueError("Published training run is missing its checkpoint pointer")
        return 0, empty_stream()
    info = json.loads(latest.read_text())
    allowed = ({f"checkpoints/step_{config['steps']:06}.pt"} if info["step"] == config["steps"]
               else {"recovery0.pt", "recovery1.pt"})
    if info["file"] not in allowed:
        raise ValueError("Unexpected checkpoint path")
    path = out / info["file"]
    if file_digest(path) != info["sha256"]:
        raise ValueError(f"Checkpoint checksum mismatch: {path}")
    data = torch.load(path, weights_only=True, map_location="cpu")
    step = data["step"]
    if (step != info["step"] or not 0 < step <= config["steps"]
            or data["config"] != config or data["arm"] != config["arm"]
            or len(data["rank_states"]) != config["world"]):
        raise ValueError("Incompatible recovery contract or arm")
    head.load_state_dict(data["raw_model"], strict=True)
    ema.load_state_dict(data["model"], strict=True)
    optimizer.load_state_dict(data["optimizer"])
    if any(int(optimizer.state[p]["step"]) != step for p in head.parameters()):
        raise ValueError("AdamW step mismatch")
    return step, data["rank_states"][rank]
