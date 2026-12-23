"""Create an isolated source tree from the known V3 revision. Fail on any drift."""
import hashlib, json, os, shutil, subprocess, tempfile
from pathlib import Path
S=Path(__file__).resolve().parent
KIT='vlm_wam_50task_kit'
REV='2602f8b2ca16cc757a4cf537b560e7346160e62f'
SOURCE='3c8e5556b8ab5ed38c982180813bcdc93d5d86bdfe39586589da978c6d72cee8'

def patch(src):
    if hashlib.sha256(src.encode()).hexdigest()!=SOURCE:
        raise ValueError('Unrecognized V3 trainer')
    edits=[
        ('    head.to(device)', '''    import geo1
    if (args.init_head or v4 or v6b or args.run_name != "mt_m1_50t_v3_geo1"
            or args.steps is not None or hp["checkpoint_every"] != 3450):
        raise ValueError("Use the registered Geo1 training recipe")
    decoder=geo1.train_check(contract,state_digest(head),out,world,device)
    head.to(device)'''),
        ('            loss.backward()', '''            instances = torch.from_numpy(__import__("numpy").stack([s["entities"] for s in samples])).to(device)
            geo_loss = geo1.alignment(decoder,prediction,target,geo1.occupancy(instances))
            loss = loss + geo1.COEF * geo_loss
            loss.backward()'''),
        ('g_loss.detach(), norm.detach()', 'g_loss.detach(), norm.detach(), geo_loss.detach()'),
        ('loss_value, gate_value, norm_value, *extra', 'loss_value, gate_value, norm_value, geo_value, *extra'),
        ('                print(f"step {step}/{steps}', '''                eta=(time.monotonic()-began)*(steps-step)/(step-start)/3600
                g_str += f" geo={geo_value:.6f} weight={geo1.COEF} train_eta_h={eta:.2f}"
                print(f"step {step}/{steps}'''),
        (' if v4 or v6b else None',''),
        ('recovery=(v4 or v6b) and kind != "permanent"', 'recovery=kind != "permanent"'),
        (' or "v6b_recipe" in contract):',' or "v6b_recipe" in contract or "geo1" in contract):'),
        ('                    if v4 or v6b:\n                        print(f"[', '                    print(f"[Geo1] saved step={step} {saved}", flush=True)\n                    if v4 or v6b:\n                        print(f"['),
        ('final_weighted_mse=loss_value,', 'final_weighted_mse=loss_value, final_geometry_loss=geo_value,'),
    ]
    for old,new in edits:
        if src.count(old)!=1: raise RuntimeError('Cannot patch '+old)
        src=src.replace(old,new)
    compile(src,'train_ddp.py','exec')
    return src

def files(root):
    return {p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob('*')) if p.is_file() and '__pycache__' not in p.parts}

def prepare(repo,base):
    dest=base/'code'
    with tempfile.TemporaryDirectory(dir=base) as tmp:
        work=Path(tmp)/'code'
        work.mkdir()
        args=['git','archive',REV,'server_scripts']+[KIT+'/'+n for n in
            'config.yaml kit_config.py train_ddp.py server.sh launch_ddp.sh training data_tools policy evaluation'.split()]
        data=subprocess.check_output(args,cwd=repo)
        subprocess.run(['tar','xf','-','-C',str(work)],input=data,check=True)
        trainer=work/KIT/'train_ddp.py'
        trainer.write_text(patch(trainer.read_text()))
        shutil.copyfile(S/'geometry.py',work/KIT/'geo1.py')
        manifest=files(work)
        if not dest.exists():work.rename(dest)
        if files(dest)!=manifest:raise RuntimeError('Existing snapshot differs, leaving it untouched')
    if not all(os.access(dest/KIT/f,os.X_OK) for f in ['server.sh','launch_ddp.sh']):
        raise ValueError('Shell entrypoints are not executable')
    path=base/'snapshot.json'
    if path.exists() and json.loads(path.read_text())!=manifest:raise ValueError('Source snapshot changed')
    if not path.exists():path.write_text(json.dumps(manifest,indent=2)+'\n')
    print('[geo1] verified source snapshot',REV,len(manifest))

if __name__=='__main__':prepare(S.parents[1]/'repo',S)
