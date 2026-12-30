"""Pin released assets and the evaluation protocol. No CUDA, simulator or GL imports required."""
from collections import Counter
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import torch
import yaml

import history
import panel
import report
from clean_pair.paired import read, write_json, clean_config
from deployment import CONTROL
from evaluation import run
from evaluation.v6b import FASTWAM_SHA256, V3_SHA256, STATS_SHA256
from kit_config import ROOT, VAE, load_config
from policy.inference import load_head, file_sha256
from policy.v6b import check_training_inputs
from training.features import asset_digests, digest_object

HERE = Path(__file__).resolve().parent
VERSION = HERE / "protocol.json"


def lock(path, value):
    if not path.exists():
        write_json(path, value)
    if read(path) != value:
        raise ValueError(f"Incompatible experiment. Preserved {path}")


def digest_files(root, files):
    return digest_object({p.relative_to(root).as_posix(): file_sha256(p) for p in sorted(set(files))})


def code_hashes(paths):
    fw, rt = paths["fastwam_root"], paths["robotwin_root"]
    assets = [*HERE.glob("*.py"), VERSION, HERE.parent / "run_interface_v1_8gpu.sh",
              HERE.parent / "geo1/check_nccl.py",
              HERE.parent / "clean_pair/paired.py", HERE.parent / "d1/patch_evaluator.py",
              ROOT / "config.yaml", ROOT / "kit_config.py", ROOT / "train_ddp.py",
              ROOT / "evaluation/random_task_seconds.json"]
    for name in ("evaluation", "policy", "training", "data_tools"):
        assets.extend((ROOT / name).rglob("*.py"))
    fw_files = [*(fw / "src/fastwam").rglob("*.py"), *(fw / "configs").rglob("*.yaml"),
                fw / "experiments/robotwin/fastwam_policy/deploy_policy.py"]
    rt_files = [*(rt / "envs").rglob("*.py"), *(rt / "task_config").glob("*.yml")]
    result = dict(release=digest_files(ROOT.parent, assets), fastwam=digest_files(fw, fw_files),
                  robotwin=digest_files(rt, rt_files))
    result["random_backgrounds"] = background_identity(rt / "assets/background_texture/unseen")
    if os.environ.get("ROBOTWIN_OIDN_DIR"):
        d = Path(os.environ["ROBOTWIN_OIDN_DIR"])
        result["oidn"] = digest_files(d, [d / ("libOpenImageDenoise" + s + ".so.2.5.1")
                                          for s in ("", "_core", "_device_cuda")])
    return result


def background_identity(folder):
    # _base_task samples [0, file_count) and create_actor loads <index>.png.
    files = [p for p in folder.iterdir() if p.is_file()]
    if not files or {p.name for p in files} != {f"{i}.png" for i in range(len(files))}:
        raise ValueError(f"Expected contiguous 0.png through {len(files)-1}.png in {folder}")
    return dict(count=len(files), sha256=digest_files(folder, files))


def versions(cfg):
    def version(name):
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            return None
    info = {k: version(k) for k in ("torch", "numpy", "Pillow", "sapien", "mplib", "opencv-python",
                                    "opencv-python-headless", "transformers", "hydra-core", "diffusers")}
    info["python"] = sys.version.split()[0]
    info["cuda"] = torch.version.cuda
    script = ("import json,importlib.metadata as m;"
              "print(json.dumps({k:m.version(k) for k in ('torch','transformers','Pillow')}))")
    info["qwen"] = json.loads(subprocess.check_output([cfg["runtime"]["qwen_python"], "-B", "-c", script]))
    return info


def prepare(out, ref, *, training, micro, workers):
    cfg = load_config()
    paths = cfg["paths"]
    rt, desc = paths["robotwin_root"], paths["description_root"]
    if (paths["output_dir"] != out or desc != ROOT / "evaluation/official_language"
            or os.environ.get("VLM_WAM_STEP_LIMIT_SCALE") != "1.0"
            or paths["vae_path"] != paths["backbone_root"] / VAE):
        raise ValueError("Expected isolated output, packaged language, released VAE and full horizons")
    tasks = run.task_list(rt, desc, ["all"])
    lang = run.load_language(desc)[1]
    if len(tasks) != 50 or not lang["commit"] or not (rt / "assets/background_texture").is_dir():
        raise ValueError("Missing RoboTwin assets, tasks or official language")
    limits = yaml.safe_load((rt / "task_config/_eval_step_limit.yml").read_text())
    settings = {d: run.sim_config(rt, tasks[0], d) for d in panel.DOMAINS}
    clean_config(rt, tasks[0])
    dr = settings["random"]["domain_randomization"]
    if not all(dr[k] for k in ("random_background", "cluttered_table", "random_light", "random_table_height")):
        raise ValueError(f"Unexpected demo_randomized settings {dr}")
    for asset, expected in [(ref, V3_SHA256), (paths["dataset_stats"], STATS_SHA256),
                            (paths["fastwam_checkpoint"], FASTWAM_SHA256)]:
        print("[interface] SHA256", asset, flush=True)
        if file_sha256(asset) != expected:
            raise ValueError(f"Wrong reference asset {asset}")
    if torch.load(paths["fastwam_checkpoint"], map_location="cpu", mmap=True, weights_only=True)["step"] != 136320:
        raise ValueError("Unexpected Fast-WAM step")
    obj = torch.load(ref, map_location="cpu", mmap=True, weights_only=True)
    hp = obj["config"]
    check_training_inputs(hp)
    head = load_head("MT-M1+", "cpu", ref)
    if (obj["step"] != 10350 or "raw_model" not in obj or set(hp["tasks"]) != set(tasks) - report.UNSEEN
            or sum(p.numel() for p in head.parameters()) != 9929700):
        raise ValueError("Not V3 A")
    train_check = None
    if training:
        import train
        train_check = train.preflight(paths, ref)
        assets = train_check["frozen_assets_sha256"]
    else:
        assets = asset_digests(paths, "M1+")
    if assets != hp["frozen_assets_sha256"]:
        raise ValueError("Frozen Wan VAE or Qwen view differs from V3 A")
    tokenizer = paths["backbone_root"] / "Wan-AI/Wan2.1-T2V-1.3B/google/umt5-xxl"
    if not (tokenizer / "spiece.model").exists() and not (tokenizer / "tokenizer.json").exists():
        raise ValueError(f"Missing action text tokenizer: {tokenizer}")
    text_model = paths["vae_path"].with_name("models_t5_umt5-xxl-enc-bf16.safetensors")
    spec = read(VERSION)
    if (spec["domains"] != run.DOMAINS or spec["groups"] != list(panel.GROUPS)
            or spec["start_seed"] != panel.START or spec["max_resets"] != panel.MAX_RESETS
            or spec["counts"] != [8, 20] or spec["bootstrap_draws"] != report.DRAWS
            or spec["bootstrap_seed"] != report.SEED or spec["A_is_L"]):
        raise ValueError("Protocol version drift")
    spec.update(tasks=tasks, limits={t: int(limits[t]) for t in tasks}, trained=hp["tasks"],
                size=20, run=out.name, control=CONTROL, checkpoint=str(ref), language=lang,
                step_136320=str(paths["fastwam_checkpoint"]), fastwam_sha256=FASTWAM_SHA256,
                v3_sha256=V3_SHA256, stats_sha256=STATS_SHA256, assets=assets, v3_config=hp,
                text_encoder_sha256=file_sha256(text_model),
                tokenizer_sha256=digest_files(tokenizer, [p for p in tokenizer.rglob("*") if p.is_file()]),
                sim_sha256=digest_object(settings), software=versions(cfg), sources=code_hashes(paths),
                micro=micro, workers_per_gpu=workers, noise_sha256=panel.NOISE,
                reset_order="expert solved, same object setup, compare fingerprint, reset policy, rollout",
                order="N/A alternate, L/Rz/Rp rotate, indexed by registered episode")
    return spec, train_check


def inventory(out, spec, scan):
    """Count validated same-run cases. Never import another run's outcomes."""
    existing = out / "plan.json"
    pending, valid, missing = [], [], []
    if existing.exists():
        old = read(existing)
        if old != dict(spec, excluded=old["excluded"]):
            raise ValueError("Plan changed. Keep this run and use a new run ID")
        if (out / "panel/lock.json").exists():
            panel.lock_panel(out, old)
            for d in panel.DOMAINS:
                for t in spec["tasks"]:
                    for r in panel.collect(out, old, d, t, spec["size"], ["N", "A"]):
                        target = {"ok": valid, "missing": missing, "pending": pending}[r["status"]]
                        target.append({k: r[k] for k in ("arm", "domain", "task", "episode", "seed", "reason")})
        else:
            for d in panel.DOMAINS:
                for t in spec["tasks"]:
                    panel.panel_for(out, old, d, t)
    elif any((out / name).exists() for name in ("results", "panel", "weights")):
        raise ValueError("Progress without a locked plan")
    if not pending and not valid and not missing:
        pending = [dict(arm=a, domain=d, task=t, count=spec["size"]) for a in ("N", "A")
                   for d in panel.DOMAINS for t in spec["tasks"]]
    for label, group in [("可复用", valid), ("待补", pending), ("复位耗尽", missing)]:
        totals = Counter()
        for r in group:
            totals[r["arm"] + "/" + r["domain"]] += r.get("count", 1)
        print("[interface]", label, dict(totals))
    print("[interface] 条件不一致", json.dumps(scan["incompatible"], ensure_ascii=False))
    for text in scan["limitations"]:
        print("[history]", text)
    return dict(reusable=valid, pending=pending, exhausted=missing, history=scan)


def audit(work, out, ref, *, training=True, micro=2, workers=2):
    spec, training_inputs = prepare(out, ref, training=training, micro=micro, workers=workers)
    excluded, scan = history.scan(work, out, spec["tasks"])
    report_data = inventory(out, spec, scan)
    path = out / "preflight" / f"{time.time_ns()}.json"
    write_json(path, dict(**report_data, excluded=excluded, reference=spec, training_inputs=training_inputs))
    print("[interface] CPU audit", path)
    if training_inputs:
        lock(out / "training_inputs.json", training_inputs)
    lock(out / "protocol.json", spec)
    return spec, excluded
