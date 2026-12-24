"""Build a sealed D1 copy of the historical trainer using only the standard library."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from patch_materials import instrument_materials
from patch_evaluator import patch_evaluator

S = Path(__file__).resolve().parent
KIT = "vlm_wam_50task_kit"
REV = "2602f8b2ca16cc757a4cf537b560e7346160e62f"
SOURCE = "3c8e5556b8ab5ed38c982180813bcdc93d5d86bdfe39586589da978c6d72cee8"


def patch(src):
    if hashlib.sha256(src.encode()).hexdigest() != SOURCE:
        raise ValueError("Unrecognized V3 trainer")
    edits = [
        ("from training.stream import BalancedBatches, CleanStream, samples_as_list",
         """from training.stream import samples_as_list
from d1_stream import BalancedBatches, CleanStream
import d1_recipe"""),
        ("background, aug_profile=aug_profile)", 'background, aug_profile=aug_profile, bank_path=out.parents[1] / "bank.npz")'),
        ("    head.to(device)", """    if (args.init_head or v4 or v6b or args.steps is not None or hp["checkpoint_every"] != 3450):
        raise ValueError("Use the registered D1 training preset")
    d1_recipe.train_check(contract, state_digest(head), out, world)
    head.to(device)"""),
        ("    start = 0", "    previous = None\n    start = 0"),
        ("        del checkpoint", '        previous = checkpoint["d1_counts"]\n        del checkpoint'),
        ("    session_counts = Counter()", """    session_counts = Counter()
    placements = d1_recipe.ExposureLog(previous, start, rank)"""),
        ('            session_counts["exposures"]', '            placements.add(samples)\n            session_counts["exposures"]'),
        ('                if v6b:\n                    eta =', '                if "d1" in contract:\n                    eta ='),
        (" if v4 or v6b else None", ""),
        (' or "v6b_recipe" in contract):', ' or "v6b_recipe" in contract or "d1" in contract):'),
        ("*, recovery=False):", "*, recovery=False, d1_counts):"),
        ("        config=contract,", "        config=contract, d1_counts=d1_counts,"),
        ("                if rank == 0:\n                    saved =", """                counts = placements.snapshot(step, device)
                if rank == 0:
                    saved ="""),
        ('recovery=(v4 or v6b) and kind != "permanent")', '''recovery=kind != "permanent", d1_counts=counts)
                    rate = 1 - sum(row[2] for row in counts) / (16 * step)
                    print(f"[d1] saved step={step} placed={rate:.2%} {saved}", flush=True)'''),
    ]
    for old, new in edits:
        if src.count(old) != 1:
            raise RuntimeError("Unexpected V3 source at " + old)
        src = src.replace(old, new)
    compile(src, "train_ddp.py", "exec")
    return src


def files(root):
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file() and "__pycache__" not in p.parts}


def prepare(repo, base):
    dest = base / "code"
    with tempfile.TemporaryDirectory(dir=base) as tmp:
        work = Path(tmp) / "code"
        work.mkdir()
        entries = "config.yaml kit_config.py train_ddp.py server.sh launch_ddp.sh training data_tools policy evaluation"
        args = ["git", "archive", REV, "server_scripts"] + [KIT + "/" + n for n in entries.split()]
        data = subprocess.check_output(args, cwd=repo)
        subprocess.run(["tar", "xf", "-", "-C", str(work)], input=data, check=True)
        for name, transform in [("train_ddp.py", patch), ("data_tools/materials.py", instrument_materials),
                                ("evaluation/run.py", patch_evaluator)]:
            path = work / KIT / name
            path.write_text(transform(path.read_text()))
        for name, target in [("augment", "d1_augment"), ("d1_stream", "d1_stream"), ("d1_recipe", "d1_recipe")]:
            shutil.copyfile(S / f"{name}.py", work / KIT / f"{target}.py")
        manifest = files(work)
        if not dest.exists():
            work.rename(dest)
        if files(dest) != manifest:
            raise RuntimeError("Existing D1 snapshot differs, leaving it untouched")
    if not all(os.access(dest / KIT / f, os.X_OK) for f in ["server.sh", "launch_ddp.sh"]):
        raise ValueError("Shell entrypoints are not executable")
    path = base / "snapshot.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError("D1 source snapshot changed")
    if not path.exists():
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(manifest, indent=2) + "\n")
        temp.replace(path)
    print("[d1] verified source snapshot", REV, len(manifest))


if __name__ == "__main__":
    prepare(S.parents[1] / "repo", S)
