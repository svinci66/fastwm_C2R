"""CPU acceptance checks for the integrated V5 launcher, planning and resume."""
import argparse
import copy
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from evaluation.v4 import paired
from policy.inference import load_head
from policy.v5 import V5Head
from train_ddp import learning_rate, save_checkpoint, state_digest, write_json
from training.v5 import LR_NEW, OFFSET, PLAN_STEPS, SEED, WARMUP_STEPS, action_index, optimizer_for, update
from training.stream import BalancedBatches
from training.v5_run import contract, permanent_steps, read_plan, restore, select_steps, step_path, verify_final


def planning():
    for seconds, steps in ((2,8280), (2.5,6900), (3,5520), (4,4899)):
        assert select_steps(seconds, 13) == steps
        assert steps*seconds <= 5.5*3600 and steps % 69 == 0
        assert permanent_steps(steps) == (steps//3,2*steps//3,steps)
        for step in range(1, 131):
            lr = lambda n: learning_rate(step, n, dict(lr=LR_NEW, final_lr=LR_NEW*0.05,
                                                      warmup_fraction=WARMUP_STEPS/n))
            assert lr(steps) == lr(PLAN_STEPS)
        assert math.isclose(lr(steps), LR_NEW*130/414)
    for rank in range(4):
        def sample(start, end):
            return [(batch,action_index(i, rank, 16)) for i, batch in enumerate(
                BalancedBatches([[i] for i in range(46)], 64, rank, 4, SEED,
                                OFFSET+start, OFFSET+end, True), OFFSET+start)]
        assert sample(0,360) == sample(0,130) + sample(130,345) + sample(345,360)
    pairs = [(True, True)]*375 + [(False, True)]*64 + [(True, False)]*65 + [(False, False)]*496
    a,b = paired(pairs),paired(pairs, "v5")
    assert a.pop("v4_success")==b.pop("v5_success")==439 and a==b and a["net"]==-1


def check_checkpoint(parent, root):
    base = torch.load(parent, map_location="cpu",weights_only=True)["config"]
    inputs = dict(tasks=base["tasks"], manifest_sha256=base["manifest_sha256"],
                  external_textures_sha256=base["external_textures_sha256"], features=base["frozen_assets_sha256"],
                  action={"fixture":"cpu"})
    cfg = contract(parent, inputs, 6900, 0.02)
    write_json(root/"plan.json", dict(config=cfg, hours=13, seconds_per_step=2.5, calibration={"action_weight":0.02}))
    assert read_plan(root)==cfg
    torch.manual_seed(SEED)
    head = V5Head(load_head("MT-M1+", "cpu", parent)).train()
    ema = copy.deepcopy(head).eval().requires_grad_(False)
    opt = optimizer_for(head)

    def advance(model, avg, optimizer, step):
        optimizer.zero_grad(set_to_none=True)
        objective = sum(p.square().mean() for p in model.parameters() if p.requires_grad)
        update(model,avg,optimizer,step,objective,objective*0.5,0.02,steps=6900)
    advance(head, ema, opt, 1)
    save_checkpoint(root, 1, head, opt, cfg, ema, recovery=True)
    fresh = V5Head(load_head("MT-M1+", "cpu",parent)).train()
    avg = copy.deepcopy(fresh).eval().requires_grad_(False)
    other = optimizer_for(fresh)
    try:
        restore(root, dict(cfg, action_weight=0.8), fresh, avg, other)
    except ValueError:
        pass
    else:
        raise AssertionError("Changed action weight accepted")
    assert restore(root,cfg,fresh,avg,other)==1
    advance(head,ema,opt,2)
    advance(fresh,avg,other,2)
    assert state_digest(head)==state_digest(fresh) and state_digest(avg)==state_digest(ema)
    # Exercise three checkpoint names and end-of-training verification with small optimizer fixtures.
    for i in permanent_steps(6900):
        for state in opt.state.values():
            state["step"].fill_(i)
        save_checkpoint(root,i,head,opt,cfg,ema)
    assert not (root/"recovery.pt").exists()
    write_json(root/"completed.json",dict(step=6900,raw_sha256=state_digest(head),ema_sha256=state_digest(ema)))
    assert verify_final(root)==step_path(root,6900)
    state = json.loads((root/"completed.json").read_text())
    write_json(root/"completed.json",dict(state,ema_sha256="broken"))
    try:
        verify_final(root)
    except ValueError:
        return
    raise AssertionError("Wrong EMA accepted")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    planning()
    with TemporaryDirectory() as d:
        check_checkpoint(args.parent, Path(d))
    print("V5 timing, identical prefix, schedule, restore, three checkpoints, EMA integrity and pairs passed")
