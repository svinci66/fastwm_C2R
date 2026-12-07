#!/usr/bin/env python3
"""Persistent container bootstrap built on the user's offline Ubuntu 22.04 apt bundle.

Restores OS-level GL/Vulkan/ffmpeg/build-essential libraries into any fresh container
in seconds (strictly read-only against users/sj/fastwam/system_deps/), refreshes
WORK_DIR/site.yaml & activate.sh, and verifies fastwam_python + cv2 + sapien.
"""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

REQUIRED_PKGS = [
    "libvulkan1",
    "libegl1",
    "libgl1",
    "libglib2.0-0",
    "libgomp1",
    "libsm6",
    "libxext6",
    "libxrender1",
    "ffmpeg",
    "build-essential",
]


def detect_share_root() -> Path:
    env_val = os.environ.get("SHARE_ROOT", "").strip()
    if env_val:
        return Path(env_val)
    base = Path("/data/share")
    if base.is_dir():
        for child in sorted(base.iterdir()):
            if (child / "users" / "sj").is_dir():
                return child
    raise SystemExit("Cannot detect SHARE_ROOT; pass SHARE_ROOT=/path/to/share")


def is_pkg_installed(pkg: str) -> bool:
    res = subprocess.run(
        ["dpkg-query", "-W", "-f=${Status}", pkg],
        capture_output=True,
        text=True,
    )
    return res.returncode == 0 and res.stdout.strip() == "install ok installed"


def ubuntu_version() -> str:
    osr = Path("/etc/os-release")
    if not osr.is_file():
        return "unknown"
    vals = {}
    for line in osr.read_text().splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            vals[k.strip()] = v.strip().strip('"')
    return f"{vals.get('ID', 'unknown')}-{vals.get('VERSION_ID', 'unknown')}"


def restore_system_deps(bundle: Path, work_tmp: Path) -> None:
    missing = [p for p in REQUIRED_PKGS if not is_pkg_installed(p)]
    if not missing:
        print(f"[sys] all {len(REQUIRED_PKGS)} required system packages already installed.")
        return

    print(f"[sys] missing packages ({len(missing)}): {missing}")
    if os.geteuid() != 0:
        raise SystemExit("Need root inside container to restore apt packages.")

    os_id = ubuntu_version()
    apt_tmp = work_tmp / "apt"
    apt_tmp.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, DEBIAN_FRONTEND="noninteractive", LC_ALL="C")

    if os_id == "ubuntu-22.04" and (bundle / "archives").is_dir() and (bundle / "lists").is_dir():
        print(f"[sys] restoring offline from read-only bundle: {bundle}")
        cmd = [
            "apt-get",
            "--no-download",
            "--no-remove",
            "--no-install-recommends",
            "--no-upgrade",
            "-o", "Debug::NoLocking=1",
            "-o", f"Dir::State::lists={bundle / 'lists'}",
            "-o", f"Dir::Cache::archives={bundle / 'archives'}",
            "-o", f"Dir::Cache::pkgcache={apt_tmp / 'pkgcache.bin'}",
            "-o", f"Dir::Cache::srcpkgcache={apt_tmp / 'srcpkgcache.bin'}",
        ]
        src_dir = bundle / "apt_sources"
        if (src_dir / "sources.list").is_file():
            cmd += ["-o", f"Dir::Etc::sourcelist={src_dir / 'sources.list'}"]
        if (src_dir / "sources.list.d").is_dir():
            cmd += ["-o", f"Dir::Etc::sourceparts={src_dir / 'sources.list.d'}"]
        cmd += ["install", "-y", *missing]
        res = subprocess.run(cmd, capture_output=True, text=True, env=env)
        if res.returncode == 0:
            still = [p for p in REQUIRED_PKGS if not is_pkg_installed(p)]
            if not still:
                print("[sys] offline restore succeeded (0 network bytes, bundle untouched).")
                return
            print(f"[sys] offline restore left missing={still}, falling back to apt-get online ...")
            missing = still
        else:
            print(f"[sys] offline restore failed ({res.returncode}): {res.stderr.strip()[-240:]}")
            print("[sys] falling back to online apt-get ...")
    else:
        print(f"[sys] container OS={os_id} (bundle targets ubuntu-22.04), using online apt-get ...")

    subprocess.run(["apt-get", "update"], check=True, env=env)
    subprocess.run(
        ["apt-get", "install", "-y", "--no-install-recommends", *missing],
        check=True,
        env=env,
    )
    still = [p for p in REQUIRED_PKGS if not is_pkg_installed(p)]
    if still:
        raise SystemExit(f"System packages still missing after install: {still}")
    print("[sys] online apt-get restore succeeded.")


def main() -> int:
    root = detect_share_root()
    repo_dir = Path(__file__).resolve().parents[1]
    work = Path(os.environ.get("WORK_DIR", str(root / "users/sj/vlm_wam_50task"))).resolve()
    bundle = root / "users/sj/fastwam/system_deps/ubuntu-22.04-amd64/bundle"
    fastwam_py = root / "users/sj/fastwam/envs/fastwam/bin/python"

    restore_system_deps(bundle, work / "tmp")

    print("\n=== Refreshing site.yaml & activate.sh ===")
    subprocess.run([sys.executable, str(repo_dir / "server_scripts/setup_site.py")], check=True)

    print("\n=== Verifying fastwam_python cv2 & sapien ===")
    res = subprocess.run(
        [str(fastwam_py), "-c", "import cv2, sapien, torch, h5py; print('FASTWAM_PY_OK', cv2.__version__, sapien.__version__, torch.__version__)"],
        capture_output=True,
        text=True,
        env=dict(os.environ, PYTHONNOUSERSITE="1"),
    )
    if res.returncode != 0:
        print("FAILED:", res.stderr.strip())
        return 1
    print(res.stdout.strip())
    return 0


if __name__ == "__main__":
    sys.exit(main())
