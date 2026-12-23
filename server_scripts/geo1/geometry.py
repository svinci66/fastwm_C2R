"""Fixed Clean-only decoder. No parameters are added to the deployed head."""
import torch
import torch.distributed as dist
from torch import nn
import numpy as np

def flatten(z):
    if z.ndim!=5 or tuple(z.shape[1:])!=(48,1,24,20):
        raise ValueError('Expected Wan latent [B,48,1,24,20]')
    p=z[:,:,0].permute(0,2,3,1)
    return torch.cat([v.flatten(1,2) for v in (p[:,:16],p[:,16:,:10],p[:,16:,10:])],1).float()

def occupancy(entities):
    if entities.ndim!=4 or tuple(entities.shape[1:])!=(2,24,20):
        raise ValueError('Expected per-class areas [B,2,24,20]')
    p=entities.permute(0,2,3,1)
    return torch.cat([v.flatten(1,2) for v in (p[:,:16],p[:,16:,:10],p[:,16:,10:])],1).float()

def edge_mask(area):
    return (area>=.05)&(area<=.95)

def label_block(im,h,w):
    # Half of the middle row contributes to each side of an odd-height cell.
    masks=(im[None]==np.array([3,4])[:,None,None]).reshape(2,h,240//h,w,320//w).transpose(1,3,0,2,4)
    H,W=masks.shape[-2:]
    a=masks.sum(axis=(-2,-1),dtype='int32')
    dx=masks[...,W//2:].sum((-1,-2),dtype='int32')-masks[...,:W//2].sum((-1,-2),dtype='int32')
    dy=masks[...,-(H//2):,:].sum((-1,-2),dtype='int32')-masks[...,:H//2,:].sum((-1,-2),dtype='int32')
    return np.stack((a,2*dx,2*dy),-1).reshape(h*w,2,3).astype('float32')/(H*W)

def labels(ims):
    if ims.shape!=(3,240,320): raise ValueError('Invalid Clean labels')
    return np.concatenate([label_block(i,h,w) for i,h,w in zip(ims,[16,8,8],[20,10,10])])

class Geometry(nn.Module):
    def __init__(self):
        super().__init__()
        self.model=nn.Sequential(nn.Conv2d(48,48,3,padding=1),nn.SiLU(),nn.Conv2d(48,32,1),nn.SiLU(),nn.Conv2d(32,6,1))
    def forward(self,z):
        blocks=[p.reshape(len(z),h,w,48).permute(0,3,1,2) for p,h,w in zip(z.split([320,80,80],dim=1),[16,8,8],[20,10,10])]
        v=[self.model(p).flatten(2) for p in blocks]
        return torch.cat(v,2).transpose(1,2).reshape(len(z),480,2,3)

def alignment(probe, pred, clean, area):
    """Compare two projected contrasts on actual edge cells. Bias cancels at equality."""
    mask=edge_mask(area)
    with torch.no_grad():
        ref=probe(flatten(clean))[...,1:]
    delta=probe(flatten(pred))[...,1:]-ref
    errors=delta.square().mean(-1)
    count=mask.sum(dim=(0,1))
    # BalancedBatches shards a fixed 64-example batch contiguously. Each pair
    # of 8-GPU ranks therefore covers one original 16-example normalization
    # group. Reduce counts only. DDP averages the local numerators' gradients
    # over eight ranks, hence the factor of two.
    scale=1
    if dist.is_initialized() and dist.get_world_size()==8:
        group=dist.get_rank()//2
        counts=count.new_zeros(4,2)
        counts[group]=count
        dist.all_reduce(counts)
        count=counts[group]
        scale=2
    per_class=scale*(errors*mask).sum(dim=(0,1))/count.clamp_min(1)
    return per_class.mean()

COEF=.039
INITIAL='5f9870c65cc3aee7283040a2e71d913580c80af8f2df52ddf8f941a9195df9ef'
REF='3fb3c563d847f1e39dacd70b86a0ce347e5e05de8c5d3811b9ac082d398e47e6'

def gpu_count(root):
    return {'v3_geometry_20261223':4, 'v3_geometry_20261223_8gpu':8}[root.name]

def load_probe(path,device):
    # Never perturb the seed or sampling stream of V3.
    with torch.random.fork_rng(devices=[]):
        net=Geometry()
    net.load_state_dict(torch.load(path,weights_only=True,map_location='cpu')['decoder'])
    return net.requires_grad_(False).eval().to(device)

def recipe(path):
    from training.features import file_digest
    return dict(version=2,world_size=gpu_count(path.parent),coefficient=COEF,decoder_sha256=file_digest(path),
                projection_code=file_digest(__file__),reference=REF,area=[.05,.95])

def train_check(contract,head_digest,out,world,device):
    from training.features import file_digest
    root=out.parents[1]
    ref=root.parent/'training/mt_m1_50t_v3/checkpoints/step_010350.pt'
    if head_digest!=INITIAL or file_digest(ref)!=REF or world!=gpu_count(root):
        raise ValueError('Unmatched V3 initialization, reference or rank count')
    expected=torch.load(ref,weights_only=True,map_location='cpu',mmap=True)['config']
    if contract!=expected:
        raise ValueError(f'V3 recipe changed: {[k for k in set(expected)|set(contract) if expected.get(k)!=contract.get(k)]}')
    path=root/'decoder.pt'
    contract['geo1']=recipe(path)
    return load_probe(path,device)
