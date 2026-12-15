"""CPU regression checks for fixed-seed resets, resume, full limits and paired counts."""
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from evaluation import run
from evaluation.v4 import episode, paired


def check(root):
    task = "adjust_bottle"
    cfg = {"paths": dict(robotwin_root=root, output_dir=root, description_root=root)}
    language = dict(files_sha256="b" * 64)
    folder = run.result_folder(cfg, task, "random", 100000, language["files_sha256"])
    run.write_json(folder / "panel.json", {"sentinel": True})
    snapshot = root / "fixed"
    rows = [dict(seed=s, episode=i, instruction="adjust bottle", scene={})
            for i, s in enumerate((100001, 100007))]
    run.write_json(snapshot / f"{task}.json", dict(task=task, domain="random", start_seed=100000,
                   language=language, accepted=rows, step_limit=400))
    ckpt = root / "fixture.pt"
    ckpt.write_bytes(b"test")
    sha = hashlib.sha256(ckpt.read_bytes()).hexdigest()
    args = SimpleNamespace(start_seed=100000, episodes=2, mode="MT-M1+", head_checkpoint=ckpt)
    sim = MagicMock()
    sim.step_lim = 400
    sim.eval_success = False
    sim.check_success.return_value = False
    seen = []

    def reset(env, row, config):
        seen.append(row["seed"])
        if len(seen) == 1:
            raise run.FlakyExpertSeed("one failed reset")
        # Simulate only the last partial action block of a 400-step rollout.
        env.take_action_cnt = 384

    def act(*args, **kwargs):
        sim.take_action_cnt += 1

    sim.take_action.side_effect = act
    from policy import inference
    policy = MagicMock()
    policy.return_value.__enter__.return_value.query.return_value = (None, [None]*24)
    sim.get_obs.return_value = dict(observation={k: {"rgb": [0]} for k in inference.CAMERAS},
                                    joint_action={"vector": [0]*14})
    modules = {"envs.utils.create_actor": SimpleNamespace(UnStableError=RuntimeError),
               "envs.adjust_bottle": SimpleNamespace(adjust_bottle=lambda: sim)}
    cwd, paths = Path.cwd(), sys.path[:]
    try:
        with patch.dict(os.environ, VLM_WAM_FIXED_PANEL_DIR=str(snapshot), VLM_WAM_STEP_LIMIT_SCALE="1.0"), \
             patch.dict(sys.modules, modules), patch.object(run, "sim_config", return_value={}), \
             patch.object(run, "load_language", return_value=(None, language)), \
             patch.object(run, "prepare_policy_scene", side_effect=reset), \
             patch.object(inference, "FrozenPolicy", policy):
            run.run_task(cfg, task, "random", args)
            run.run_task(cfg, task, "random", args)
            assert seen == [100001, 100007, 100001]
            assert sim.take_action.call_count == 32
            assert json.loads((folder/"panel.json").read_text()) == {"sentinel": True}
            assert episode(folder, sha, task, rows[0], 400) is False
            for bad_row, limit in ((rows[0], 260), (dict(rows[0], instruction="changed"), 400)):
                try:
                    episode(folder, sha, task, bad_row, limit)
                except ValueError:
                    continue
                raise AssertionError("Accepted a mismatched episode")
    finally:
        os.chdir(cwd)
        sys.path[:] = paths


if __name__ == "__main__":
    with TemporaryDirectory() as d:
        check(Path(d))
    counts = paired([(True, True)]*4 + [(True, False)] + [(False, True)]*3 + [(False, False)]*2)
    assert counts["net"] == 2 and counts["retention"] == 0.8 and counts["mcnemar_exact_two_sided"] == 0.625
    assert paired([(False, False)])["retention"] is None
    print("Fixed-seed retries, resume, full-limit checks and paired counts passed.")
