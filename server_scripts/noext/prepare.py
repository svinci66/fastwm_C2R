"""Freeze the original V3 training kit and the shared eight-GPU evaluation helpers."""
import hashlib
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile

SRC = Path(__file__).resolve().parent
REPO = SRC.parents[1]
KIT = "vlm_wam_50task_kit"
# The training kit here is identical to 2602f8b. This revision also pins
# the reusable panel audit, first-observation recorder and NCCL test.
REV = "1d9fd573119d0c3a31d7df183b324056a069d6b3"


def trainer(src):
    """Keep the original sampler, renderer, objective, optimizer and EMA."""
    edits = [
        ('    stream = CleanStream(', '''    import noext
    noext.check_inputs(args, paths, hp, out, world)
    stream = CleanStream('''),
        ('    head.to(device)', '''    noext.check_contract(contract, state_digest(head), rank)
    head.to(device)'''),
        ('                if v6b:\n                    eta =', '                if not v4:\n                    eta ='),
        (' if v4 or v6b else None', ''),
        ('recovery=(v4 or v6b) and kind != "permanent"', 'recovery=kind != "permanent"'),
        ('    if not recovery and ("v4_parent_sha256" in contract or "v5_parent_sha256" in contract or "v6b_recipe" in contract):',
         '    if not recovery:'),
        ('''                    if v4 or v6b:
                        print(f"[{'V4' if v4 else 'V6-B'}] saved step={step} {saved}", flush=True)''',
         '                    print(f"[noext] saved step={step} {saved}", flush=True)'),
    ]
    for before, after in edits:
        if src.count(before) != 1:
            raise ValueError("Unrecognized training source near " + before)
        src = src.replace(before, after)
    compile(src, "train_ddp.py", "exec")
    return src


def assemble(root):
    code = root / "code"
    code.mkdir()
    items = "config.yaml kit_config.py train_ddp.py server.sh launch_ddp.sh training data_tools policy evaluation"
    files = [f"{KIT}/{name}" for name in items.split()]
    files += ["server_scripts/run_8gpu_eval.sh", "server_scripts/d1/check_nccl.py",
              "server_scripts/d1/patch_evaluator.py", "server_scripts/d1/panel.py"]
    archive = subprocess.check_output(["git", "archive", REV, *files], cwd=REPO)
    subprocess.run(["tar", "xf", "-", "-C", str(code)], input=archive, check=True)
    # run.sh already activated the site, then pinned NoExt outputs, GPUs and horizons.
    # Do not allow a second site activation to overwrite those settings during evaluation.
    evaluator = code / "server_scripts/run_8gpu_eval.sh"
    source = evaluator.read_text()
    activate = 'source "$WORK_DIR/activate.sh"'
    if source.count(activate) != 1:
        raise ValueError("Unexpected site activation in the evaluator")
    evaluator.write_text(source.replace(activate, ': "${VLM_WAM_CONFIG:?Use the NoExt launcher}"'))
    helpers = code / "server_scripts/d1"
    (helpers / "panel.py").rename(root / "paired_base.py")
    nccl = helpers / "check_nccl.py"
    nccl.write_text(nccl.read_text().replace("[d1]", "[noext]"))
    patch_evaluator = runpy.run_path(str(helpers / "patch_evaluator.py"))["patch_evaluator"]
    kit = code / KIT
    for name, transform in [("train_ddp.py", trainer), ("evaluation/run.py", patch_evaluator)]:
        path = kit / name
        path.write_text(transform(path.read_text()))
    shutil.copyfile(SRC / "noext.py", kit / "noext.py")
    for name in ("panel.py", "run.sh", "train.sh"):
        shutil.copyfile(SRC / name, root / name)


def digests(root):
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file() and "__pycache__" not in p.parts}


def prepare(dest):
    manifest = dest / "snapshot.json"
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        root = Path(tmp)
        assemble(root)
        expected = digests(root)
        if manifest.exists():
            if json.loads(manifest.read_text()) != expected:
                raise ValueError("NoExt source changed. Preserving the previous snapshot.")
        elif (dest / "training").exists():
            raise ValueError("Existing NoExt training has no source snapshot")
        for item in root.iterdir():
            target = dest / item.name
            if target.exists():
                same = (digests(target) == digests(item) if item.is_dir()
                        else item.read_bytes() == target.read_bytes())
                if not same:
                    raise ValueError(f"Changed snapshot at {target}. Preserving the previous run.")
            else:
                item.rename(target)
        if not manifest.exists():
            staging = root / "snapshot.json"
            staging.write_text(json.dumps(expected, indent=2) + "\n")
            staging.replace(manifest)
    for name in ("server.sh", "launch_ddp.sh"):
        if not os.access(dest / "code" / KIT / name, os.X_OK):
            raise ValueError(f"Non-executable entrypoint {name}")
    print(f"[noext] Verified {len(expected)} source files, base={REV}")


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
