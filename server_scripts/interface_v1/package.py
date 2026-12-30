"""Build a reproducible offline kit, restricted to experiment files and pinned Git sources."""
import argparse
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
import subprocess
import tarfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
KIT = Path("vlm_wam_50task_kit")
NAME = "interface_v1_20261230"


def sources():
    commit = json.loads((HERE / "protocol.json").read_text())["base_commit"]
    prior = ["server_scripts/clean_pair/paired.py", "server_scripts/d1/patch_evaluator.py",
             "server_scripts/geo1/check_nccl.py"]
    prior += [str(KIT / entry) for entry in ("config.yaml", "kit_config.py", "train_ddp.py",
                                              "training", "policy", "data_tools", "evaluation")]
    tracked = subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", commit, "--", *prior], cwd=ROOT, text=True).splitlines()
    if not set(prior[:6]).issubset(tracked):
        raise ValueError("Incomplete base commit")
    files = [p for p in tracked if p.endswith(".py") or p.endswith("config.yaml")
             or "/official_language/" in p or p.endswith("random_task_seconds.json")]
    subprocess.run(["git", "diff", "--quiet", commit, "--", *files], cwd=ROOT, check=True)
    files += ["INTERFACE_V1.md", "INTERFACE_BUDGET.md", "server_scripts/run_interface_v1_8gpu.sh"]
    files += [str(p.relative_to(ROOT)) for p in [*HERE.glob("*.py"), HERE / "protocol.json"]]
    contents = {}
    for name in sorted(files):
        path = ROOT / name
        if path.is_symlink() or path.resolve() != path or not path.is_file():
            raise ValueError(f"Unexpected source {name}")
        contents[name] = path.read_bytes()
    contents["SHA256SUMS"] = "".join(f"{sha256(data).hexdigest()}  {path}\n"
                                      for path, data in contents.items()).encode()
    return contents


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="Directory for a new .tar.gz and .sha256")
    args = parser.parse_args()
    contents = sources()
    args.destination.mkdir(exist_ok=True, parents=True)
    path = args.destination / (NAME + ".tar.gz")
    check = path.with_name(path.name + ".sha256")
    if path.exists() or check.exists():
        raise FileExistsError("Choose a new destination to preserve the earlier release")
    with path.open("xb") as outer, gzip.GzipFile(filename="", fileobj=outer, mode="wb", mtime=0) as gz:
        with tarfile.open(mode="w", fileobj=gz) as archive:
            for name, data in contents.items():
                info = tarfile.TarInfo(f"{NAME}/{name}")
                info.mode = 0o755 if name.endswith(".sh") else 0o644
                info.size = len(data)
                archive.addfile(info, io.BytesIO(data))
    digest = sha256(path.read_bytes()).hexdigest()
    with check.open("x") as stream:
        stream.write(f"{digest}  {path.name}\n")
    print(f"{len(contents)} files, {path.stat().st_size} bytes, {digest}  {path}")


if __name__ == "__main__":
    main()
