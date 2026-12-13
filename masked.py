"""Four complementary views at 75% effective masking. Keep every location once.

The original checkpoint is unchanged. The upstream ground_truth API takes the
fraction of a supplied mask to hide. We hide 100% of each 75%-volume mask.
"""
from pathlib import Path
import json,sys,os
sys.path.insert(0,os.getcwd())
import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
from common import config,manifest,save,sha,write_json,folder
from features import signature
from encoder import load

MASK_RATIO=.75

def masks(seed):
    groups=int(1/(1-MASK_RATIO))
    assert groups==4
    g=torch.Generator().manual_seed(seed)
    keep=torch.randperm(4096,generator=g).reshape(groups,-1)
    m=torch.ones(groups,4096,dtype=torch.bool)
    m.scatter_(1,keep,False)
    assert (~m).sum(0).eq(1).all() and m.sum(1).eq(3072).all()
    return m

@torch.inference_mode()
def encode(model,volume,seed,partition):
    if volume.shape!=(1,128,128,128) or not torch.isfinite(volume).all():
        raise ValueError('Expected one finite preprocessed T1')
    torch.manual_seed(seed)
    device=model.cls_token.device
    x=volume[None].to(device,dtype=torch.float32).expand(4,-1,-1,-1,-1)
    m=masks(partition).to(device)
    gt=m.reshape(4,1,16,16,16)
    for dim in (2,3,4):
        gt=gt.repeat_interleave(8,dim)
    results={}
    def capture(l):
        def hook(module,inputs,out):
            results[l]=out.detach().clone()
        return hook
    hooks=[model.blocks[k-1].register_forward_hook(capture(k)) for k in (3,6)]
    try:
        final,actual,ids=model.forward_encoder(x,masking_type='ground_truth',
            mask_ratio=1.,ground_truth=gt.float())
    finally:
        for h in hooks:
            h.remove()
    if not torch.equal(actual.bool(),m) or final.shape!=(4,1025,768):
        raise RuntimeError('Upstream mask layout changed')
    results[12]=final
    # ids maps spatial index to rank in visible-then-hidden order.
    view,position=torch.where(~m)
    rank=ids[view,position]
    if not torch.equal(rank.reshape(4,-1).sort(1).values,torch.arange(1024,device=device).expand(4,-1)):
        raise RuntimeError('Invalid inverse permutation')
    u=final.new_empty((3,4096,768))
    for i,l in enumerate((3,6,12)):
        u[i,position]=results[l][view,rank+1]
    if not torch.isfinite(u).all() or not torch.isfinite(final).all():
        raise ValueError('Nonfinite model output')
    return final[:,0].mean(0).float().cpu(),F.normalize(u.float(),dim=-1).cpu()

def settings(c):
    out=dict(c)
    out['output']=c['output']/'mask75'
    out['_signature']=signature(c)+['four-complementary-views',MASK_RATIO,sha(__file__)]
    return out

def collect(base,c,cohort,model,extract):
    from experiments import scan
    data=manifest(c,cohort)
    stats=[]
    for i,r in enumerate(data.itertuples(),1):
        src=folder(base,cohort,r.t1_id)
        dst=folder(c,cohort,r.t1_id)
        dst.mkdir(parents=True,exist_ok=True)
        info=json.loads((src/'meta.json').read_text(encoding='utf8'))
        assert info['subject']==r.subject and info['t1_id']==r.t1_id and info['signature']==signature(base)
        info.update(signature=signature(c))
        target=dst/'meta.json'
        if target.exists() and cohort!='pilot':
            if json.loads(target.read_text(encoding='utf8'))!=info:
                raise RuntimeError('Stale masked cache')
            continue
        for filename in ['t1.nii.gz','seg.nii.gz']:
            path=dst/filename
            if not path.exists():
                path.symlink_to(src/filename)
            assert path.samefile(src/filename)
        x=torch.from_numpy(scan(src)[0][None])
        cls,u=extract(model,x,c['seed'])
        with np.load(src/'tokens.npz') as z:
            tmp=dst/'pending.npz'
            np.savez(tmp,cls=cls.numpy(),tokens=u.numpy(),occ=z['occ'],volumes=z['volumes'],icv=z['icv'])
            tmp.replace(dst/'tokens.npz')
        write_json(info,target)
        if cohort=='pilot':
            _,w=encode(model,x,c['seed'],c['seed']+1)
            stats.append((u*w).sum(-1).mean(-1).tolist())
        if i%20==0 or i==len(data):
            print(f'{i}/{len(data)} masked {cohort}',flush=True)
    if stats:
        q=pd.DataFrame(dict(layer=[3,6,12],n=len(stats),partition_cosine=np.mean(stats,0)))
        save(q,c['output']/'pilot'/'partition.csv')

def main(k):
    import experiments
    from analysis import analyze,global_analysis
    from score_many import score_many
    from summarize import summaries
    from crossed import report
    base=config()
    c=settings(base)
    if json.loads((base['output']/'pilot'/'gate.json').read_text())['go'] is not True:
        raise RuntimeError('Pilot failed')
    model=load(c)
    def fixed(model,x,seed):
        return encode(model,x,seed,c['seed'])
    experiments.extract=fixed
    if k!='pilot' and not (c['output']/'pilot'/'gate.json').is_file():
        raise RuntimeError('Missing masked pilot')
    collect(base,c,k,model,fixed)
    if k=='pilot':
        d=c['output']/'pilot'
        experiments.perturb(c,model,manifest(c,k))
        p=pd.read_csv(d/'perturbations.csv')
        rep=p[p.experiment=='repeat'][['target_response','remote_response']].to_numpy()
        assert rep.shape==(90,2) and rep.max()<1e-6 and len(p)==810
        save(report(p,c['seed'],'tokens'),d/'cross_tokens.csv')
        write_json(dict(go=True,visible_per_pass=1024,views=4,max_repeat=float(rep.max())),d/'gate.json')
        return
    score_many(c,k,6)
    del model
    torch.cuda.empty_cache()
    if k=='index':
        from benchmark import augment
        analyze(c,'train')
        analyze(c,k)
        augment(c)
    else:
        analyze(c,k)
    summaries(c,k)
    if k!='all':
        global_analysis(c,k)

if __name__=='__main__':
    if sys.argv[1] not in ('pilot','index','all','abeta'):
        raise ValueError('Expected pilot, index, all or abeta')
    main(sys.argv[1])
