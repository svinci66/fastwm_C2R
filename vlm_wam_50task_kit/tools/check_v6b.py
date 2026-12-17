"""CPU checks for state modulation, EMA reload, task coverage and prefix reuse."""
import contextlib
import io
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from evaluation import run
from evaluation.v6b import outcome, schedule
from policy import inference
from policy.heads import MultiTaskHead, spatial_gate_loss
from policy.v6b import V6B_CONFIG, V6BHead
from train_ddp import v4_save_kind


def check_head(path):
    torch.manual_seed(17)
    cfg = dict(mode="M1+", refiner_channels=128, refiner_layers=3, model_width=384, num_blocks=4,
               ff_widths=[1536], shallow_gate=True, dual_shallow=True, spatial_gate=True, shallow_dim=192)
    visual = MultiTaskHead(**cfg)
    head = V6BHead(visual)
    assert sum(p.numel() for p in head.parameters() if p.requires_grad) == 10104996
    inputs = dict(q=torch.randn(1, 241, 2560), shallow=torch.randn(1, 3, 16, 20, 1024),
                  shallow_early=torch.randn(1, 3, 16, 20, 1024))
    state = torch.randn(1, 14)
    with torch.no_grad():
        assert torch.equal(visual(**inputs), head(**inputs, state=state))
    opt = torch.optim.AdamW(head.parameters(), lr=3e-4)
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        z, logits = head(**inputs, state=state, return_gate_logits=True)
        (z.float().square().mean() + 0.05 * spatial_gate_loss(logits, torch.ones(1, 24, 20))).backward()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in head.parameters())
        opt.step()
    assert all(t.abs().max() > 0 for t in head.state_net[-1].weight.split((576, 384, 384)))
    torch.save(dict(config=dict(cfg, **V6B_CONFIG), model=head.state_dict()), path)
    loaded = inference.load_head("MT-M1+", "cpu", path)
    with torch.no_grad():
        a, ga = loaded(**inputs, state=state, return_gate_logits=True)
        b, gb = loaded(**inputs, state=-state, return_gate_logits=True)
        assert torch.equal(head(**inputs, state=state), a)
        assert not torch.equal(a, b) and not torch.equal(ga, gb)


def check_rollout(root, scale):
    task, domain = "adjust_bottle", "random"
    cfg = {"paths": dict(robotwin_root=root, output_dir=root, description_root=root)}
    language = dict(files_sha256="c" * 64)
    folder = run.result_folder(cfg, task, domain, 100000, language["files_sha256"])
    rows = [dict(seed=100000+i, episode=i, instruction="test", scene={}) for i in range(20)]
    run.write_json(root / f"{task}.json", dict(task=task, domain=domain, start_seed=100000,
                   language=language, accepted=rows, step_limit=48, v6b_scale=scale))
    ckpt = root / "test.pt"
    ckpt.write_bytes(b"fixture")
    sha = inference.file_sha256(ckpt)
    args = SimpleNamespace(start_seed=100000, episodes=8, mode="MT-M1+", head_checkpoint=ckpt)
    sim = MagicMock()
    sim.step_lim = 48
    sim.eval_success = False
    sim.check_success.return_value = False
    sim.get_obs.return_value = dict(observation={k: {"rgb": [0]} for k in inference.CAMERAS},
                                    joint_action={"vector": [0]*14})
    seen = []

    def reset(env, row, config):
        seen.append(row["seed"])
        env.take_action_cnt = 0

    def act(*args, **kwargs):
        sim.take_action_cnt += 1

    sim.take_action.side_effect = act
    fake = MagicMock()
    fake.return_value.__enter__.return_value.query.return_value = (None, [None]*24)
    modules = {"envs.utils.create_actor": SimpleNamespace(UnStableError=RuntimeError),
               "envs.adjust_bottle": SimpleNamespace(adjust_bottle=lambda: sim)}
    cwd, paths = Path.cwd(), sys.path[:]
    try:
        with patch.dict(os.environ, VLM_WAM_FIXED_PANEL_DIR=str(root), VLM_WAM_STEP_LIMIT_SCALE=str(scale)), \
             patch.dict(sys.modules, modules), patch.object(run, "sim_config", return_value={}), \
             patch.object(run, "load_language", return_value=(None, language)), \
             patch.object(run, "prepare_policy_scene", side_effect=reset), \
             patch.object(inference, "FrozenPolicy", fake), contextlib.redirect_stdout(io.StringIO()):
            run.run_task(cfg, task, domain, args)
            assert len(seen) == 8
            args.episodes = 20
            run.run_task(cfg, task, domain, args)
            run.run_task(cfg, task, domain, args)
            assert seen == [r["seed"] for r in rows]
            cap = 48 if scale == 1.0 else 31
            assert sim.take_action.call_count == 20 * cap
            assert not outcome(folder, sha, task, rows[-1], cap, cap)
            os.environ["VLM_WAM_STEP_LIMIT_SCALE"] = "0.65" if scale == 1.0 else "1.0"
            try:
                run.run_task(cfg, task, domain, args)
            except ValueError:
                return
            raise AssertionError("Accepted a scale mismatch")
    finally:
        os.chdir(cwd)
        sys.path[:] = paths


if __name__ == "__main__":
    torch.set_num_threads(2)
    for n in (8, 12, 20):
        for slots in (4, 8, 12, 16):
            groups = schedule(slots, n)
            tasks = [task for group in groups for task in group]
            assert len(groups) == slots and all(groups) and len(tasks) == len(set(tasks)) == 50
    assert [s for s in range(1, 10351) if v4_save_kind(s, 10350, 3450) == "permanent"] == [3450, 6900, 10350]
    with TemporaryDirectory() as d:
        check_head(Path(d) / "head.pt")
        for scale in (1.0, 0.65):
            check_rollout(Path(d) / str(scale), scale)
    print("V6-B state, gradient, loading, schedule, fixed-limit and prefix reuse checks passed.")
