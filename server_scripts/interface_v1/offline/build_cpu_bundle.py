"""Package the local interface release and build its single-file CPU launcher."""

import argparse
from base64 import encodebytes
from hashlib import sha256
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parent
SCRIPT = r'''#!/usr/bin/env bash
# Run with bash, even when the file is on a noexec mount. Never source this file.
if [[ "${BASH_SOURCE[0]}" != "$0" ]]; then
    echo '请用 bash interface_v1_cpu.sh 执行，勿用 source。' >&2
    return 2
fi
set -euo pipefail
die() { echo "[CPU] $*" >&2; exit 2; }
if [[ $# -gt 1 || ( $# -eq 1 && $1 != --na-only ) ]]; then
    die "用法：bash interface_v1_cpu.sh [--na-only]"
fi
bundle=$(realpath -- "${BASH_SOURCE[0]}")
work=${INTERFACE_CPU_WORK_DIR:-/data/share/1919650160032350208/users/sj/vlm_wam_50task}
cd -- "$work" || die "无法进入服务器工作目录 $work"
for f in activate.sh site.yaml; do
    [[ -f "$f" && -r "$f" ]] || die "缺少或无法读取 $PWD/$f"
done
pkg=interface_v1_20261230
out=runs/interface_v1_paper01
for d in "$pkg" runs "$out"; do
    [[ ! -L "$d" ]] || die "拒绝向链接目录写入 $PWD/$d"
done
mkdir -p -- "$out"
log=$(mktemp "$PWD/$out/cpu.XXXXXXXX.log")
echo "[CPU] 本次日志 $log"
exec > >(tee -a "$log") 2>&1
tmp=$(mktemp -d "$PWD/.interface_unpack.XXXXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
echo '[CPU] 1/3 校验内嵌的原始离线包'
sed '1,/^__INTERFACE_ARCHIVE__$/d' "$bundle" | base64 -d > "$tmp/package.tar.gz" ||
    die '内嵌文件不完整，请重新上传完整的 interface_v1_cpu.sh'
(cd "$tmp" && echo '__SHA256__  package.tar.gz' | sha256sum --check -) ||
    die '压缩包校验失败，请重新上传完整的 interface_v1_cpu.sh'
echo "[CPU] 2/3 核对 $PWD/$pkg"
tar -xzf "$tmp/package.tar.gz" -C "$tmp"
(cd "$tmp/$pkg" && sha256sum --quiet --check SHA256SUMS)
if [[ ! -e "$pkg" ]]; then
    mv -nT -- "$tmp/$pkg" "$pkg"
fi
if [[ -d "$tmp/$pkg" ]]; then
    [[ -d "$pkg" && ! -L "$pkg" ]] && diff -qr --no-dereference -- "$tmp/$pkg" "$pkg" ||
        die "现有 $PWD/$pkg 与原始包不一致，已保留原件并中止"
    echo '[CPU] 已有目录与原始包一致，原样使用'
fi
echo "[CPU] 3/3 启动 CPU 预检 ${1:-全五臂}，不启动训练或闭环评测"
export INTERFACE_RUN_ID=paper01 CUDA_VISIBLE_DEVICES=''
bash "$pkg/server_scripts/run_interface_v1_8gpu.sh" --preflight "$@" || {
    rc=$?
    echo "[CPU] 预检失败，退出码 $rc。请查看上方报错或执行 tail -n 50 $log" >&2
    exit "$rc"
}
exit 0
__INTERFACE_ARCHIVE__
'''


def build(destination):
    target = destination / "interface_v1_cpu.sh"
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"Choose a new directory to preserve {target}")
    subprocess.run([sys.executable, "-B", str(HERE.parent / "package.py"), str(destination)], check=True)
    archive = destination / "interface_v1_20261230.tar.gz"
    payload = archive.read_bytes()
    digest = sha256(payload).hexdigest()
    if archive.with_suffix(".gz.sha256").read_text().split() != [digest, archive.name]:
        raise ValueError(f"Package checksum mismatch: {archive}")
    data = SCRIPT.replace("__SHA256__", digest).encode() + encodebytes(payload)
    with target.open("xb") as file:
        file.write(data)
    print(f"{len(data)} bytes, {sha256(data).hexdigest()}  {target}")
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="A new directory for the archive and CPU launcher")
    build(parser.parse_args().destination)
