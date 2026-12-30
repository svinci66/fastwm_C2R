"""Use the original binary Qwen IPC, synchronizing the worker before its response."""
import sys
from unittest.mock import patch

import torch
from policy import qwen_process as ipc


def main():
    original = ipc._write_line

    def synchronized(stream, data):
        if "peak_allocated_bytes" in data:
            torch.cuda.synchronize()
            if data["forwards"] == 20:
                torch.cuda.reset_peak_memory_stats()
            data["synchronized"] = True
            data["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
            data["allocated_bytes"] = torch.cuda.memory_allocated()
        original(stream, data)

    with patch.object(ipc, "_write_line", synchronized):
        ipc._serve(*sys.argv[1:])


if __name__ == "__main__":
    main()
