"""Compare V3-NoExt to historical V3 A on its full-horizon Random panel."""
import argparse
import json
from pathlib import Path
import sys

import torch

S = Path(__file__).resolve().parent
if S.parent.name == "server_scripts":  # Local CPU tests use the same source as staging.
    sys.path.insert(0, str(S.parents[1]))
    from server_scripts.d1 import panel as base
else:
    import paired_base as base

NEW = S / "training/mt_m1_50t_v3_noext" / base.FINAL
PREVIEW = "v3_vs_noext_preview_8.json"
FULL = "v3_vs_noext.json"


def make_report(panels, count, sha, trained, reference, actual):
    """Reuse the frozen paired statistics, excluding the D1-specific decision rule."""
    report = base.make_report(panels, count, sha, trained, reference, actual, "A")
    report.pop("suggest_second_seed", None)
    report["noext_sha256"] = report.pop("d1_sha256")
    for stats in (report["overall"], report["without_bounds_sensitive"],
                  *report["splits"].values(), *report["tasks"].values()):
        stats["noext_success"] = stats.pop("d1_success")
        if "d1_rate" in stats:
            stats["noext_rate"] = stats.pop("d1_rate")
    return report


def compare(panels, count, sha):
    actual = base.read_panel(S, sha, panels, count)
    if actual is None:
        raise SystemExit("Incomplete NoExt panel. Rerun the launcher to resume the same seeds.")
    trained = set(torch.load(NEW, weights_only=True, map_location="cpu", mmap=True)["config"]["tasks"])
    reference = base.baseline(panels)
    if count == 20:
        prefix = {t: flags[:8] for t, flags in actual.items()}
        base.locked(S / PREVIEW, make_report(panels, 8, sha, trained, reference, prefix), False)
    report = make_report(panels, count, sha, trained, reference, actual)
    target = S / (PREVIEW if count == 8 else FULL)
    base.locked(target, report, True)
    print(f"[noext] Verified paired report at {target}")
    print(json.dumps({k: report[k] for k in ("overall", "splits")}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "ready", "compare"])
    parser.add_argument("--count", type=int, choices=[8, 20], default=20)
    args = parser.parse_args()
    if base.S != S:
        parser.error("Use server_scripts/run_noext_8gpu.sh to stage the isolated panel")
    print("[noext] Checking V3 A and NoExt with the shared [d1] panel utilities")
    panels = base.setup(base.load_config(), args.mode == "prepare")
    if args.mode == "prepare":
        base.baseline(panels)
        return
    sha = base.file_sha256(NEW)
    if args.mode == "ready":
        if base.read_panel(S, sha, panels, args.count, resume=True) is None:
            raise SystemExit(3)
        return
    compare(panels, args.count, sha)


if __name__ == "__main__":
    main()
