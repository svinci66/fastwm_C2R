"""One fresh simulator per domain and task. Run via launch.py under its exclusive lock."""
from pathlib import Path
import sys
import panel
from clean_pair.paired import read


if __name__ == "__main__":
    out = Path(sys.argv[1])
    panel.worker(out, read(out / "plan.json"), sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5:])
