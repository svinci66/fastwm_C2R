"""Inspect the complete upload tree and archive members, including serialized metadata."""
import argparse
import ast
import json
from pathlib import Path
import re
import zipfile

import yaml


ROOT = Path(__file__).resolve().parent.parent
# Construct anchors in parts so the checker can scan its own source as well.
ANCHORS = (b"/" + b"home/", b"/" + b"Users/", b"/" + b"mnt/", b"/" + b"tmp/",
           b"/" + b"opt/conda/", b"/" + b"miniconda3/envs/", b"/" + b"root/")
PATH_MARKER = re.compile(b"|".join(re.escape(x) for x in ANCHORS))
ABSOLUTE = re.compile(r"^/(?:[\w.~-]+/)+[\w.~-]*")


def absolute_scalar(value):
    if isinstance(value, str):
        return bool(ABSOLUTE.match(value))
    if isinstance(value, dict):
        return any(absolute_scalar(v) for pair in value.items() for v in pair)
    if isinstance(value, (tuple, list)):
        return any(absolute_scalar(v) for v in value)
    return False


def has_absolute_literal(path):
    ext = path.suffix.lower()
    if ext == ".py":
        return any(isinstance(n, ast.Constant) and absolute_scalar(n.value)
                   for n in ast.walk(ast.parse(path.read_text())))
    if ext == ".json":
        return absolute_scalar(json.loads(path.read_text()))
    if ext == ".jsonl":
        with path.open() as stream:
            return any(absolute_scalar(json.loads(line)) for line in stream if line.strip())
    if ext in {".yml", ".yaml"}:
        return absolute_scalar(yaml.safe_load(path.read_text()))
    return False


def search(stream):
    tail = b""
    size = max(map(len, ANCHORS))
    for block in iter(lambda: stream.read(1 << 20), b""):
        if PATH_MARKER.search(tail + block):
            return True
        tail = block[-size:]
    return False


def audit(root):
    files = 0
    members = 0
    errors = []
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root)
        if path.is_symlink() or any(x in {"__pycache__", ".git", "features", ".venv"} for x in rel.parts):
            errors.append(str(rel))
            continue
        if not path.is_file():
            continue
        files += 1
        if has_absolute_literal(path):
            errors.append(str(rel))
        if path.suffix.lower() in {".mp4", ".mov", ".mkv", ".webm", ".pyc"}:
            errors.append(str(rel))
        with path.open("rb") as stream:
            if search(stream):
                errors.append(str(rel))
        if zipfile.is_zipfile(path):
            with zipfile.ZipFile(path) as archive:
                for name in archive.namelist():
                    members += 1
                    with archive.open(name) as stream:
                        if name.startswith("/") or ".." in Path(name).parts or search(stream):
                            errors.append(f"{rel}!{name}")
    return dict(files=files, zip_members=members, issues=sorted(set(errors)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    result = audit(p.parse_args().root.resolve())
    print(json.dumps(result, indent=2))
    raise SystemExit(bool(result["issues"]))
