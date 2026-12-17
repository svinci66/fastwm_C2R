"""Read V6-B progress in a CPU container without importing torch or loading checkpoints."""
import json
import os
from pathlib import Path
import re


def main():
    runs = Path(os.environ.get("WORK_DIR", Path(__file__).resolve().parents[2])) / "runs"
    out = runs / "training" / os.environ.get("RUN_NAME", "mt_m1_50t_v6b")
    log = out / "train.log"
    if not log.exists():
        raise SystemExit(f"No log yet: {log}")
    lines = log.read_text(errors="replace").splitlines()
    for prefix in ("[V6-B] ", "step "):
        print(next((line for line in reversed(lines) if line.startswith(prefix)), ""))
    digests = re.findall(r"Verified step 10350 EMA, SHA256=([0-9a-f]{64})", "\n".join(lines))
    if not digests:
        print("Waiting for verified final EMA. Latest training log:")
        print("\n".join(lines[-3:]))
        return
    sha = digests[-1]
    for suffix, root in (("", runs), ("_65", out / "short65")):
        log = out / f"eval{suffix}.log"
        if not log.exists():
            continue
        lines = log.read_text(errors="replace").splitlines()
        print(next((s for s in reversed(lines) if "Random 50 x" in s and "attempt=" in s), ""))
        path = root / "evaluation/same-seed-expert-reset-v1"
        done = 0
        for file in (out / f"random_panel{suffix}").glob("*.json"):
            panel = json.loads(file.read_text())
            tag = panel["language"]["files_sha256"][:16]
            folder = path / file.stem / "random" / f"seed-100000-{tag}" / f"MT-M1+_{sha[:16]}"
            done += len({p.stem for p in folder.glob("[0-9]*.json")} & {str(r["seed"]) for r in panel["accepted"]})
        print(f"Episode files: {done}/1000")
        for file in sorted(out.glob(f"v3_vs_v6b{suffix}*.json")):
            report = json.loads(file.read_text())
            if report["v6b_sha256"] == sha and report["step_limit_scale"] == (0.65 if suffix else 1.0):
                print(file.name, json.dumps(report["overall"], indent=2))


if __name__ == "__main__":
    main()
