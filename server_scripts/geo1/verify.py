"""Fit the geometry projection on Clean TRAIN trajectories only, then verify the final EMA."""
import json, sys, time, os
from pathlib import Path
import torch, numpy as np

S=Path(__file__).resolve().parent
D=S/'decoder.pt'
OLD=S.parent/'training/mt_m1_50t_v3/checkpoints/step_010350.pt'
OUT=S/'training/mt_m1_50t_v3_geo1'
sys.path.insert(0,str(S/'code/vlm_wam_50task_kit'))
from geometry import Geometry, REF, labels, flatten, edge_mask, recipe, load_probe, gpu_count
from policy.encoders import load_vae, encode_wan
from policy.inference import load_head
from training.features import file_digest, digest_object
from kit_config import load_config

def training_rows(root):
    # frames imports the renderer and OpenCV, which depend on libGL in the GPU container.
    with (root/'manifest.jsonl').open(encoding='utf-8') as stream:
        return [r for r in map(json.loads,stream) if r['split']=='train']

def select(rows,tasks):
    # Leave the official holdout untouched. Split by episode inside the training set.
    result={'fit':[],'check':[]}
    for task in tasks:
        sample=[r for r in rows if r['task']==task]
        if any(r['split']!='train' for r in sample): raise ValueError('Train-only decoder')
        groups=sorted(set(r['seed'] for r in sample),key=lambda s:digest_object([task,s,17]))
        if len(groups)<6: raise ValueError('Insufficient trajectories: '+task)
        for part,keys,n in [('fit',groups[2:],64),('check',groups[:2],8)]:
            subset=sorted([r for r in sample if r['seed'] in keys],key=lambda r:digest_object(['cells',r['file']]))
            if len(subset)<n: raise ValueError(f'{task} has {len(subset)} frames for {part}')
            result[part].extend(subset[:n])
    groups={k:{(r['task'],r['seed']) for r in values} for k,values in result.items()}
    if groups['fit'] & groups['check']:raise ValueError('Cross-split overlap')
    return result

def fit(train,check,device,epochs=16):
    torch.manual_seed(17)
    x,y=train
    net=Geometry().to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.001)
    for epoch in range(epochs):
        if epoch==12:opt.param_groups[0]['lr']=.001
        for ids in torch.randperm(len(x),device=device).split(32):
            opt.zero_grad(set_to_none=True)
            t=y[ids]
            loss=((net(x[ids])-t).square().mean(-1)*(1+4*edge_mask(t[...,0]))).mean()
            loss.backward()
            opt.step()
        if (epoch+1)%4==0:print('[geo1] decoder epoch',epoch+1,float(loss.detach()),flush=True)
    net.eval().requires_grad_(False)
    z,t=check
    p=torch.cat([net(block) for block in z.split(32)])
    pos=y.mean(0).expand_as(t)
    edge=edge_mask(t[...,0])
    errors={}
    for c,name in enumerate(['object','robot']):
        mask=edge[...,c]
        def rmse(pred):
            return float((pred[...,c,1:]-t[...,c,1:])[mask].square().mean().sqrt())
        errors[name]=dict(cells=int(mask.sum()),rmse=rmse(p),position_rmse=rmse(pos))
    validate(errors)
    return net,errors

def validate(errors):
    if set(errors)!={'object','robot'}:raise ValueError('Missing decoder metrics')
    for name,m in errors.items():
        if m['cells']<=0 or not 0<m['rmse']<m['position_rmse']<2:
            raise ValueError(f'Unusable Clean readout for {name}: {m}')

def data(paths,plan,device):
    from data_tools.frames import decode_rgb, VIEWS
    vae=load_vae(paths['fastwam_root'],paths['vae_path'],device)
    output={}
    for part,rows in plan.items():
        x=[];y=[]
        for i,r in enumerate(rows):
            path=paths['prepared_dir']/r['file']
            if file_digest(path)!=r['file_sha256']:raise ValueError('Frame mismatch '+str(path))
            with np.load(path,allow_pickle=False) as f:
                rgb=np.stack([decode_rgb(f[c]) for c in VIEWS])
                y.append(labels(f['labels']))
            x.append(encode_wan(vae,rgb,device))
            if i%256==0:print('[geo1] Clean VAE',part,i+1,len(rows),flush=True)
        output[part]=(flatten(torch.stack(x)),torch.from_numpy(np.stack(y)).to(device))
    return output

def pre(paths,base,cpu=False):
    if paths['prepared_dir']!=S.parent/'prepared' or paths['output_dir']!=S:
        raise ValueError('Incorrect output or data root')
    if (file_digest(paths['prepared_dir']/'manifest.jsonl')!=base['manifest_sha256']
        or file_digest(paths['vae_path'])!=base['frozen_assets_sha256']['vae']):
        raise ValueError('Wrong Clean manifest or Wan VAE')
    plan=select(training_rows(paths['prepared_dir']),base['tasks'])
    selected={k:[r['file'] for r in v] for k,v in plan.items()}
    if cpu:
        if len(base['tasks'])!=46 or not Path(os.environ['EXTERNAL_BG_DIR']).is_dir():
            raise ValueError('Wrong task count or missing backgrounds')
        for part,subset in plan.items():
            for row in subset:
                f=paths['prepared_dir']/row['file']
                if file_digest(f)!=row['file_sha256']:
                    raise ValueError('Mismatched Clean frame '+str(f))
            print('[geo1] checked Clean train files',part,len(subset))
        head=load_head('MT-M1+','cpu',OLD)
        if sum(t.numel() for t in head.parameters())!=9929700:
            raise ValueError('Unexpected V3 architecture')
        return
    if torch.cuda.device_count()!=gpu_count(S):raise ValueError(f'Expected {gpu_count(S)} visible GPUs')
    signature=dict(plan=digest_object(selected),manifest=base['manifest_sha256'],reference=REF,
                   code=file_digest(S/'geometry.py'),verify=file_digest(Path(__file__)))
    if not D.exists():
        if (OUT/'latest.json').exists():raise ValueError('Original decoder missing on resume')
        device=torch.device('cuda:0')
        begin=time.monotonic()
        samples=data(paths,plan,device)
        net,errors=fit(samples['fit'],samples['check'],device)
        temp=D.with_suffix('.tmp')
        torch.save(dict(decoder=net.cpu().state_dict(),signature=signature,errors=errors,
                        seconds=time.monotonic()-begin),temp)
        temp.replace(D)
    saved=torch.load(D,map_location='cpu',weights_only=True)
    if signature!=saved['signature']:raise ValueError('Projection setup changed')
    validate(saved['errors'])
    net=load_probe(D,'cpu')
    if not all(torch.isfinite(p).all() for p in net.parameters()): raise ValueError('Invalid decoder')
    report=dict(signature=signature,errors=saved['errors'],selected=selected,seconds=saved['seconds'],recipe=recipe(D))
    lock=S/'decoder.json'
    if lock.exists() and json.loads(lock.read_text())!=report:raise ValueError('Projection checksum changed')
    if not lock.exists():lock.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('[geo1] verified frozen probe',report['errors'],report['seconds'])

def post(base):
    final=OUT/'checkpoints/step_010350.pt'
    expected=dict(base,geo1=recipe(D))
    for step in (3450,6900,10350):
        ck=torch.load(OUT/f'checkpoints/step_{step:06d}.pt',weights_only=True,map_location='cpu',mmap=True)
        if ck['step']!=step or ck['config']!=expected:raise ValueError('Checkpoint config mismatch')
        if not all(torch.isfinite(t).all() for k in ('model','raw_model') for t in ck[k].values()):
            raise ValueError('Nonfinite weights')
        states=ck['optimizer']['state']
        if len(states)!=91 or any(int(t['step'])!=step for t in states.values()):
            raise ValueError('Optimizer is incomplete')
    head=load_head('MT-M1+','cpu',final)
    if sum(t.numel() for t in head.parameters())!=9929700:raise ValueError('Changed V3 architecture')
    record=dict(step=10350,sha256=file_digest(final),reference=REF,recipe=expected['geo1'])
    dest=S/'verified.json'
    if dest.exists() and json.loads(dest.read_text())!=record:raise ValueError('Final model changed')
    if not dest.exists():dest.write_text(json.dumps(record,indent=2)+'\n')
    print('[geo1] verified final EMA',record)

def main():
    if file_digest(OLD)!=REF:raise ValueError('Expected V3 A')
    base=torch.load(OLD,weights_only=True,map_location='cpu',mmap=True)['config']
    if sys.argv[1:] == ['cpu']: pre(load_config()['paths'],base,cpu=True)
    elif sys.argv[1:] == ['pre']: pre(load_config()['paths'],base)
    elif sys.argv[1:] == ['post']:post(base)
    else:raise SystemExit('verify.py cpu|pre|post')

if __name__=='__main__':main()
