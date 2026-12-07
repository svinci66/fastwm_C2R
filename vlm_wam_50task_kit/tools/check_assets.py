"""Check configured external weights, or compare an entire local asset snapshot."""
import argparse
import hashlib
import json
from pathlib import Path

from kit_config import ROOT, load_config


def file_sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify(config, scope):
    paths = config["paths"]
    roots = dict(qwen=paths["qwen_dir"], leaderboard=paths["fastwam_checkpoint"].parent,
                 backbones=paths["backbone_root"], fastwam_source=paths["fastwam_root"],
                 simulator=paths["robotwin_root"])
    records = json.loads((ROOT / "env/external_sha256.json").read_text())
    errors = []
    checked = 0
    for group, entry in records.items():
        for row in entry["files"]:
            name = row["name"]
            path = roots[group] / name
            if scope != "snapshot":
                if group in {"fastwam_source", "simulator"}:
                    continue
                if group == "qwen" and name in {".gitattributes", "README.md", "configuration.json"}:
                    continue
                if group == "leaderboard" and (scope == "train" or name not in {"step_136320.pt", "dataset_stats.json"}):
                    continue
                if group == "backbones" and scope == "train" and not name.endswith("Wan2.2_VAE.safetensors"):
                    continue
            if group == "backbones" and name.endswith("Wan2.2_VAE.safetensors") and scope == "train":
                path = paths["vae_path"]
            if group == "leaderboard" and name in {"step_136320.pt", "dataset_stats.json"}:
                path = paths["fastwam_checkpoint" if name.endswith(".pt") else "dataset_stats"]
            if not path.is_file() or path.stat().st_size != row["bytes"] or file_sha(path) != row["sha256"]:
                errors.append(f"{group}/{name}")
            checked += 1
    if errors:
        raise SystemExit("Missing or different external files:\n" + "\n".join(errors))
    print(f"{checked} external files verified ({scope})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    parser.add_argument("--scope", choices=("train", "inference", "snapshot"), default="inference")
    args = parser.parse_args()
    verify(load_config(args.config), args.scope)
