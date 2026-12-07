"""Atomic per-episode writes and a deterministic, gated task/episode/frame manifest."""
from collections import Counter, defaultdict
from contextlib import contextmanager
import fcntl
import json
from pathlib import Path
import tempfile


@contextmanager
def file_lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


@contextmanager
def atomic_text(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, suffix=".tmp", delete=False) as handle:
        tmp = Path(handle.name)
        try:
            yield handle
            handle.flush()
            tmp.chmod(0o644)
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def write_json(path, value):
    with atomic_text(path) as dest:
        json.dump(value, dest, ensure_ascii=False, indent=2, allow_nan=False)
        dest.write("\n")


def load_json(path):
    return json.loads(Path(path).read_text())


def write_lines(path, rows):
    with atomic_text(path) as dest:
        for row in rows:
            dest.write(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")


def reindex(root):
    root = Path(root)
    # Distinct tasks may be replayed on different GPUs.
    with file_lock(root / ".index.lock"):
        splits = []
        task_frames = defaultdict(list)
        counts = defaultdict(Counter)
        for path in sorted((root / "episodes").glob("*/e*/registration.json")):
            ep = load_json(path)
            split = {k: ep[k] for k in ("task", "episode", "seed", "split", "length", "passed", "reasons")}
            split["registration"] = path.relative_to(root).as_posix()
            splits.append(split)
            count = counts[ep["task"]]
            count["total"] += 1
            if ep["passed"]:
                count[ep["split"]] += 1
                task_frames[ep["task"]].extend(ep["frames"])
        eligible = [task for task, c in counts.items() if c["total"] == 50 and c["train"] >= 36 and c["holdout"] >= 1]
        write_lines(root / "splits.jsonl", splits)
        write_lines(root / "manifest.jsonl", (f for task in sorted(eligible) for f in task_frames[task]))
