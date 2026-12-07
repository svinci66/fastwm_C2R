"""Shared path and interpreter settings for the portable RoboTwin kit."""
import copy
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
DEFAULT = ROOT / "config.yaml"
VAE = Path("DiffSynth-Studio/Wan-Series-Converted-Safetensors/Wan2.2_VAE.safetensors")


def _read(path):
    with path.open(encoding="utf-8") as stream:
        values = yaml.safe_load(stream)
    if not isinstance(values, dict):
        raise ValueError(f"Invalid configuration in {path}")
    return values


def _expand(raw):
    value = os.path.expanduser(os.path.expandvars(str(raw)))
    if "$" in value:
        raise ValueError(f"Unresolved environment variable in {raw!r}")
    return value


def load_config(config=None):
    """Load shipped settings, merge an optional site YAML and apply environment overrides.

    Paths in a site YAML are relative to that file. Inherited paths retain their
    meaning relative to the shipped configuration. Relative environment overrides
    resolve from the current working directory.
    """
    path = Path(config or os.environ.get("VLM_WAM_CONFIG") or DEFAULT).expanduser().resolve()
    defaults = _read(DEFAULT)
    cfg = copy.deepcopy(defaults)
    site = {} if path == DEFAULT else _read(path)
    for key, entries in site.items():
        if key not in cfg or not isinstance(entries, dict):
            raise ValueError(f"Unknown or invalid config section {key!r}")
        unknown = entries.keys() - cfg[key].keys()
        if unknown:
            raise ValueError(f"Unknown settings in {key}: {sorted(unknown)}")
        cfg[key].update(entries)
    for section in ("paths", "runtime"):
        for key, value in cfg[section].items():
            env = os.environ.get(f"VLM_WAM_{key.upper()}")
            base = Path.cwd() if env is not None else (
                path.parent if key in site.get(section, {}) else DEFAULT.parent
            )
            value = env if env is not None else value
            if value is None or value == "":
                cfg[section][key] = None
                continue
            expanded = _expand(value)
            if section == "runtime" and "/" not in expanded:
                cfg[section][key] = expanded
            else:
                resolved = (base / expanded).resolve()
                cfg[section][key] = resolved if section == "paths" else str(resolved)
    if cfg["paths"]["vae_path"] is None:
        cfg["paths"]["vae_path"] = cfg["paths"]["backbone_root"] / VAE
    return cfg
