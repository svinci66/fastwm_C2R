"""Read-only inventory of previous runs. No verdict is used for sampling or reuse."""
from collections import Counter
import csv
import json
import os
from pathlib import Path
import re

from evaluation.v6b import FASTWAM_SHA256, V3_SHA256
from training.features import digest_object

SKIP = {"__pycache__", ".git", "feature_cache", "cache", "checkpoints", "code", "assets",
        "logs", "observations", "envs", "tensorboard", "wandb"}
SEEDS = {"seed", "scene_seed", "env_seed", "episode_seed", "reset_seed", "seeds", "seed_list",
         "accepted", "rejected", "rejections", "excluded", "initial_seed", "eval_seed"}
DOMAIN = {"demo_clean": "clean", "clean": "clean", "random": "random", "demo_randomized": "random"}


def _seed_key(key):
    return key in SEEDS or key.endswith("_seeds")


def _metadata(record):
    # Never pass outcomes into the inventory, including for partial histories.
    return {k: v for k, v in record.items() if k not in {"success", "win", "score", "success_rate",
                                                         "paired_outcome_065", "controls", "chunks"}}


def _candidates(value, tasks, task=None, seed_field=None):
    # A bare JSON seed list, or one scalar per JSONL line, has no field name.
    # Only accept whole integers in this case, never numbers embedded in prose.
    if seed_field is None:
        seed_field = (isinstance(value, list) and all(str(v).strip().isdigit() for v in value)
                      or isinstance(value, (int, str)) and str(value).strip().isdigit())
    if isinstance(value, dict):
        explicit = value.get("task") or value.get("task_name")
        if isinstance(explicit, str) and explicit:
            if explicit not in tasks:
                return
            task = explicit
        for k, v in value.items():
            if k in {"initial", "sources", "language", "metrics", "state", "views", "actions"}:
                continue
            if k in tasks:
                yield from _candidates(v, tasks, k, True)
            elif _seed_key(k):
                yield from _candidates(v, tasks, task, True)
            elif re.fullmatch(r"73[0-9]{4}", k):
                # Some manifests index the episode by its seed, without repeating it in the row.
                owner = (v.get("task") or v.get("task_name")) if isinstance(v, dict) else None
                yield owner if isinstance(owner, str) and owner in tasks else task, int(k)
            elif isinstance(v, (dict, list)):
                yield from _candidates(v, tasks, task, k in DOMAIN and seed_field)
    elif isinstance(value, list):
        for v in value:
            yield from _candidates(v, tasks, task, seed_field)
    elif seed_field and isinstance(value, (str, int)):
        for s in re.findall(r"(?<![0-9])73[0-9]{4}(?![0-9])", str(value)):
            yield task, int(s)


def _csv_metadata(record):
    # Use header names for legacy clean_pair's native/v3 columns, never their verdicts.
    fields = {"task", "task_name", "domain", "mode", "arm", "policy", "head_sha256",
              "weight_sha256", "fastwam_sha256"}
    meta = {k: v.strip() for k, v in record.items() if k and v and (k in fields or _seed_key(k))}
    if "seed" not in meta:
        for key in ("scene_seed", "env_seed", "episode_seed", "reset_seed", "initial_seed", "eval_seed"):
            if key in meta:
                meta["seed"] = meta[key]
                break
    if not any(k in meta for k in ("mode", "arm", "policy", "head_sha256", "weight_sha256")):
        for key in ("native", "v3"):
            if key in record or record.get("comparison") == "A-N":
                meta[key] = {}
    return meta


def _branches(record, plans):
    """Identify candidates by exact weights where available, not by a generic MT-M1+ tag."""
    if not isinstance(record, dict):
        return
    meta = record.get("identity", record.get("metadata", record))
    if not isinstance(meta, dict):
        return
    row = meta.get("row", meta)
    if not isinstance(row, dict) or "seed" not in row:
        return
    domain = DOMAIN.get(str(meta.get("domain")), "unknown")
    plan = plans.get(str(meta.get("plan")), {})
    for key, arm, sha, field in (("native", "N", FASTWAM_SHA256, "fastwam_sha256"),
                                 ("v3", "A", V3_SHA256, "v3_sha256")):
        if isinstance(record.get(key), dict):
            label = arm if plan.get(field) == sha else arm + "?"
            yield label, domain, record[key]
    tag = str(meta.get("arm", meta.get("mode", meta.get("policy", "")))).lower()
    sha = meta.get("head_sha256", meta.get("weight_sha256"))
    if tag in {"n", "native", "fastwam", "fast-wam"}:
        label = "N" if meta.get("fastwam_sha256", sha) == FASTWAM_SHA256 else "N?"
    elif sha == V3_SHA256:
        label = "A"
    elif not sha and tag in {"a", "v3", "v3_a"}:
        label = "A?"
    else:
        return
    result = record.get("outcome", record)
    if isinstance(result, dict):
        yield label, domain, result


def scan(work, out, tasks):
    """Return conservative task exclusions and a JSON-serializable audit. Never follow links."""
    root = Path(os.path.abspath(work)) / "runs"
    out = Path(os.path.abspath(out))
    tasks = set(tasks)
    seeds = {t: set() for t in sorted(tasks)}
    if "click_bell" in tasks:
        seeds["click_bell"].update((730000, 730001))  # local integration check, both domains
    sources, groups, plans, plan_files = {}, {}, {}, []
    warnings, skipped = [], Counter()
    ambiguous = set()

    def warn(path, reason):
        skipped[reason] += 1
        if len(warnings) < 30:
            warnings.append(dict(path=os.path.relpath(path, root), reason=reason))

    def exclude(task, seed):
        if task is None:
            ambiguous.add(seed)
        else:
            seeds[task].add(seed)

    def inspect(record, rel, stats, task):
        if isinstance(record, dict) and "sha256" in record and isinstance(record.get("data"), dict):
            record = record["data"]
        if isinstance(record, dict) and rel.name == "plan.json":
            plan = {k: record[k] for k in ("fastwam_sha256", "v3_sha256", "domain", "instruction_type", "protocol")
                    if isinstance(record.get(k), str)}
            # Match sealed clean_pair metadata to the original plan identity.
            plan["path"] = str(rel)
            plan_id = digest_object(record)
            plans[plan_id] = plan
            plan_files.append(dict(plan, plan_id=plan_id))
            stats["plans"] += 1
        for t, seed in _candidates(record, tasks, task):
            exclude(t, seed)
        if isinstance(record, dict) and isinstance(record.get("accepted"), list):
            stats["panels"] += 1
            stats["accepted_rows"] += len(record["accepted"])
        for arm, domain, result in _branches(record, plans):
            key = rel.parts[0], arm, domain
            entry = groups.setdefault(key, dict(source=key[0], arm=arm, domain=domain, files=0,
                                                 records=0, csv_rows=0, with_rgb=0, with_full_initial=0,
                                                 example=str(rel)))
            entry["records"] += 1
            entry["csv_rows"] += int(rel.suffix == ".csv")
            if entry.get("_last_file") != str(rel):
                entry["files"] += 1
                entry["_last_file"] = str(rel)
            initial = result.get("initial")
            if isinstance(initial, dict):
                entry["with_rgb"] += int(bool(initial.get("rgb_sha256")))
                full = {"rgb_sha256", "camera_sha256", "state", "actors_sha256", "articulations_sha256",
                        "table_xy", "table_z", "clutter"}
                entry["with_full_initial"] += int(full.issubset(initial))

    def visit(path, rel, stats, task):
        if path.suffix not in {".json", ".jsonl", ".csv"} and not (
                path.suffix == ".txt" and "seed" in path.name):
            return
        if path.is_symlink() or not path.is_file():
            warn(path, "link_or_special_file")
            return
        if path.stem in tasks:
            task = path.stem
        if task and path.stem.isdigit() and 730000 <= int(path.stem) < 740000:
            exclude(task, int(path.stem))
        # Old V2/B/Geo1/B0+/other head caches use the seed itself as the filename.
        # Record the seed only. Their contents cannot be evidence for N or A.
        if (task and path.stem.isdigit() and re.fullmatch(r"(?:MT-)?(?:M1|B0)\+_[0-9a-f]{16}", path.parent.name)
                and path.parent.name != "MT-M1+_" + V3_SHA256[:16]):
            stats["other_head_paths"] += 1
            return
        if path.name.startswith("summary_") or "summaries" in rel.parts:
            stats["aggregate_files_only"] += 1
        if path.suffix in {".json", ".txt"} and path.stat().st_size > 16 << 20:
            warn(path, "oversize_nonstream_file")
            return
        with path.open(encoding="utf-8-sig", newline="") as f:
            if path.suffix == ".csv":
                table = csv.DictReader(f)
                if not any(_seed_key(name) for name in table.fieldnames or []):
                    stats["aggregate_files_only"] += 1
                    return
                stats["seed_csv"] += 1
                for record in table:
                    inspect(_csv_metadata(record), rel, stats, task)
            elif path.suffix == ".jsonl":
                stats["jsonl_files"] += 1
                for line in f:
                    if not line.strip():
                        continue
                    try:
                        record = json.loads(line, object_hook=_metadata)
                    except json.JSONDecodeError:
                        warn(path, "invalid_jsonl_line")
                        continue
                    stats["jsonl_rows"] += 1
                    inspect(record, rel, stats, task)
            elif path.suffix == ".txt":
                stats["seed_lists"] += 1
                for t, seed in _candidates(f.read(), tasks, task, True):
                    exclude(t, seed)
            else:
                record = json.load(f, object_hook=_metadata)
                if isinstance(record, list):
                    for item in record:
                        inspect(item, rel, stats, task)
                else:
                    inspect(record, rel, stats, task)
                stats["json_files"] += 1

    if root.is_symlink() or root.parent.is_symlink() or not root.is_dir():
        warn(root, "missing_or_linked_runs")
    else:
        for dirname, dirs, files in os.walk(root, followlinks=False,
                                           onerror=lambda exc: warn(exc.filename, type(exc).__name__)):
            base = Path(dirname)
            rel = base.relative_to(root)
            task = next((s for s in reversed(rel.parts) if s in tasks), None)
            dirs.sort()
            for name in list(dirs):
                path = base / name
                if path == out or name in SKIP or name.startswith(".") or (
                        name == "episodes" and base.name == "prepared"):
                    dirs.remove(name)
                elif path.is_symlink():
                    warn(path, "linked_directory")
                    dirs.remove(name)
                elif task and name.isdigit() and 730000 <= int(name) < 740000:
                    exclude(task, int(name))
            for name in sorted(files):
                if name.startswith("."):
                    continue
                path, relative = base / name, rel / name
                source = relative.parts[0]
                stats = sources.setdefault(source, Counter())
                try:
                    visit(path, relative, stats, task)
                except (OSError, UnicodeError, ValueError, csv.Error, TypeError, AttributeError, RecursionError) as exc:
                    warn(path, type(exc).__name__)
    excluded = {t: sorted(values | ambiguous) for t, values in seeds.items()}
    incompatible = []
    for key in sorted(groups):
        group = groups[key]
        group.pop("_last_file")
        group["reasons"] = ["other_run_or_protocol"]
        if group["arm"].endswith("?"):
            group["reasons"].append("unverified_checkpoint")
        if group["with_full_initial"] < group["records"]:
            group["reasons"].append("incomplete_fingerprints")
        incompatible.append(group)
    return excluded, dict(
        root=str(root), excluded_count=sum(map(len, excluded.values())), ambiguous_seeds=sorted(ambiguous),
        sources={k: dict(v) for k, v in sources.items() if v}, incompatible=incompatible,
        plans=plan_files, skipped=dict(skipped), warnings=warnings,
        limitations=[
            "历史记录仅用于排重和核对条件。其他运行的记录不复用。问号表示权重未核实。指纹仅统计字段覆盖。",
            "CSV 只读取种子和身份线索，不据结果赋值。仅有 native、v3 列名或 A-N 比较名时标为疑似。"
            "同一回合可能有多个来源或预览副本，记录行数不代表独立回合数。",
            "仅扫描 runs 中可读的 JSON、JSONL、CSV 和种子文本。排除当前运行、链接、代码、日志、缓存、权重、"
            "prepared/episodes 原始文件和超过 16 MiB 的非流式文件。未留清单、外部目录与未解析部分无法证明无重叠。",
            "任务内跨域排除候选区间 730000–739999 的历史种子，包含已拒绝种子与本机 click_bell 730000、730001。"
            "无任务归属的候选种子保守地排除于全部任务。"
        ])
