"""One persistent, offline Qwen loader per GPU, using a separate Python environment."""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

KIT_ROOT = Path(__file__).resolve().parents[1]
RGB_SHAPE = (3, 240, 320, 3)
SHALLOW_SHAPE = (3, 16, 20, 1024)
FEATURE_SHAPES = ((241, 2560), SHALLOW_SHAPE)


def shapes_for_blocks(shallow_blocks=(5,)):
    return ((241, 2560),) + (SHALLOW_SHAPE,) * len(tuple(shallow_blocks))


def _parse_blocks(spec):
    return tuple(int(x) for x in str(spec).split(",") if x.strip())


def _line(stream):
    line = stream.readline()
    if not line:
        raise RuntimeError("Qwen worker closed its pipe. See the worker traceback on stderr.")
    return json.loads(line)


def _write_line(stream, data):
    stream.write(json.dumps(data).encode("utf8") + b"\n")


def _array(stream, shape, dtype):
    count = int(np.prod(shape)) * np.dtype(dtype).itemsize
    buf = bytearray(count)
    if stream.readinto(buf) != count:
        raise EOFError("Incomplete Qwen IPC tensor")
    return np.frombuffer(buf, dtype=dtype).reshape(shape)


class QwenProcess:
    """Call with a three-camera RGB array and the official instruction, in a with block."""
    def __init__(self, python, model_dir, device, shallow_blocks=(5,)):
        self.shallow_blocks = tuple(int(i) for i in shallow_blocks)
        self.feature_shapes = shapes_for_blocks(self.shallow_blocks)
        self.command = [str(python), "-m", "policy.qwen_process", str(model_dir), str(device)]
        if self.shallow_blocks != (5,):
            self.command.append(",".join(str(i) for i in self.shallow_blocks))
        self.device = torch.device(device)
        self.child = None
        self.metrics = {}

    def __enter__(self):
        env = {**os.environ, "HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false",
               "PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1"}
        self.child = subprocess.Popen(self.command, cwd=KIT_ROOT, env=env,
                                      stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        try:
            self.metrics = _line(self.child.stdout)
            if not self.metrics.get("ready") or self.metrics["trainable_parameters"]:
                raise RuntimeError(f"Invalid frozen Qwen handshake: {self.metrics}")
            if tuple(self.metrics.get("shallow_blocks", (5,))) != self.shallow_blocks:
                raise RuntimeError(f"Qwen shallow_blocks mismatch: {self.metrics}")
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def __call__(self, views, instruction):
        if views.shape != RGB_SHAPE or views.dtype != np.uint8 or not instruction.strip():
            raise ValueError("Qwen expects three 240×320 RGB views and a nonempty instruction")
        _write_line(self.child.stdin, {"instruction": instruction})
        self.child.stdin.write(memoryview(np.ascontiguousarray(views)).cast("B"))
        self.child.stdin.flush()
        self.metrics.update(_line(self.child.stdout))
        return tuple(torch.from_numpy(_array(self.child.stdout, shape, np.uint16))
                     .view(torch.bfloat16).to(self.device) for shape in self.feature_shapes)

    def call_batch(self, items):
        if len(items) == 1:
            return [self(*items[0])]
        instructions = []
        for views, instruction in items:
            if views.shape != RGB_SHAPE or views.dtype != np.uint8 or not instruction.strip():
                raise ValueError("Qwen expects three 240×320 RGB views and a nonempty instruction")
            instructions.append(instruction)
        _write_line(self.child.stdin, {"batch": instructions})
        for views, _ in items:
            self.child.stdin.write(memoryview(np.ascontiguousarray(views)).cast("B"))
        self.child.stdin.flush()
        self.metrics.update(_line(self.child.stdout))
        results = []
        for _ in items:
            results.append(tuple(torch.from_numpy(_array(self.child.stdout, shape, np.uint16))
                                 .view(torch.bfloat16).to(self.device) for shape in self.feature_shapes))
        return results

    def __exit__(self, exc_type, exc, tb):
        if self.child is None:
            return
        try:
            self.child.stdin.close()
        except BrokenPipeError:
            pass
        self.child.stdout.close()
        try:
            self.child.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self.child.kill()
            self.child.wait()
        status = self.child.returncode
        self.child = None
        if status and exc_type is None:
            raise RuntimeError(f"Qwen worker exited with status {status}")


def _serve(model_dir, device, shallow_spec="5"):
    # Reserve stdout for the wire protocol, including when native libraries print.
    output = os.fdopen(os.dup(sys.stdout.fileno()), "wb")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    from policy.encoders import FrozenQwen
    import transformers

    shallow_blocks = _parse_blocks(shallow_spec)
    expected_shapes = shapes_for_blocks(shallow_blocks)
    device = torch.device(device)
    torch.cuda.set_device(device)
    qwen = FrozenQwen(model_dir, device, shallow_blocks=shallow_blocks)
    try:
        params = list(qwen.model.parameters())
        trainable = sum(p.numel() for p in params if p.requires_grad)
        if trainable:
            raise RuntimeError("Qwen must remain frozen")
        _write_line(output, dict(ready=True, parameters=sum(p.numel() for p in params),
                                 trainable_parameters=trainable, torch=str(torch.__version__),
                                 transformers=transformers.__version__, forwards=0,
                                 shallow_blocks=list(shallow_blocks)))
        output.flush()
        total = 0
        with torch.inference_mode():
            for header in sys.stdin.buffer:
                msg = json.loads(header)
                if "batch" in msg:
                    instrs = msg["batch"]
                    items = [(_array(sys.stdin.buffer, RGB_SHAPE, np.uint8), ins) for ins in instrs]
                    batch_out = qwen.call_batch(items)
                    total += len(items)
                else:
                    views = _array(sys.stdin.buffer, RGB_SHAPE, np.uint8)
                    batch_out = [qwen(views, msg["instruction"])]
                    total += 1
                if any(p.grad is not None for p in params):
                    raise RuntimeError("Frozen Qwen has a gradient")
                for features in batch_out:
                    for feature, shape in zip(features, expected_shapes, strict=True):
                        if tuple(feature.shape) != shape or feature.dtype != torch.bfloat16 or feature.requires_grad:
                            raise RuntimeError("Invalid frozen Qwen output")
                _write_line(output, dict(forwards=total, grad_tensors=0,
                                         peak_allocated_bytes=torch.cuda.max_memory_allocated(device)))
                for features in batch_out:
                    for feature in features:
                        bits = feature.contiguous().view(torch.uint16).cpu().numpy()
                        output.write(memoryview(bits).cast("B"))
                output.flush()
    finally:
        if hasattr(qwen, "close"):
            qwen.close()
        output.close()


if __name__ == "__main__":
    _serve(*sys.argv[1:])
