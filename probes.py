"""Report local edit responses and aggregate decoder profiles using MRI only."""
import sys
import numpy as np
import pandas as pd
import nibabel as nib
from common import save,manifest,MTC,SFC
from adapt import selected
from encoder import load
from experiments import perturb,latent
from crossed import projection,report

def edits(c,model):
    root=c['output']
    out=root/'summary'
    pilot=manifest(c,'pilot')
    assert len(pilot)==30 and set(pilot.t1_id)<=set(manifest(c,'train').t1_id)
    perturb(c,model,pilot)
    a=pd.read_csv(root/'pilot/perturbations.csv')
    assert len(a)==30*27
    b=projection(c)
    stats=[]
    for kind,d in [('token',a),('D',b)]:
        for (l,e,t),x in d.groupby(['layer','experiment','dose']):
            target=e!='remote'
            col='target_response' if target else 'remote_response'
            y=x[col].to_numpy()
            z=x['remote_response' if target else 'target_response'].to_numpy()
            u=d[(d.layer==l)&(d.experiment==e)].pivot(index='t1_id',columns='dose',values=col)
            m=(np.diff(u.to_numpy(),axis=1)>0).all(1).sum() if u.shape[1]==3 else np.nan
            rng=np.random.default_rng(c['seed'])
            idx=rng.integers(len(y),size=(5000,len(y)))
            def bounds(v):
                return np.quantile(v[idx].mean(1),[.025,.975])
            lo,hi=bounds(y-z)
            stats.append(dict(kind=kind,layer=l,edit=e,dose=t,n=len(y),local=y.mean(),other=z.mean(),
                        difference=(y-z).mean(),low=lo,high=hi,monotone=m,max_local=y.max(),
                        signed=x[col.replace('response','signed')].mean() if kind=='D' else np.nan))
    save(pd.DataFrame(stats),out/'edits.csv')
    save(pd.concat([report(a,c['seed'],'token'),report(b,c['seed'],'D')]),out/'projection.csv')
    print('FINISHED edits',flush=True)

def profiles(c):
    root=c['output']/'latent'
    pairs=len(pd.read_csv(root/'pairs.csv'))
    rows=[];maps=[]
    for roi in [MTC,SFC]:
        table=pd.read_csv(root/roi/'recon_qc.csv')
        blocks=np.load(root/(roi+'.npz'))['blocks'].reshape(16,16,16)
        assert table.t1_id.nunique()==20 and len(table)==200
        assert table.gray_white.notna().all()
        # A direction contrast with paired resampling of validation subjects.
        g=table.pivot(index='t1_id',columns=['kind','alpha'],values='gray_white')
        signed={k:g[k,2]-g[k,-2] for k in ['matched','random']}
        def summary(diff):
            v=diff.to_numpy()
            rng=np.random.default_rng(c['seed'])
            lo,hi=np.quantile(rng.choice(v,(5000,len(v))).mean(1),[.025,.975])
            return diff.mean(),lo,hi
        diff,lo,hi=summary(signed['matched']-signed['random'])
        for (kind,alpha),part in table.groupby(['kind','alpha']):
            span,low,high=summary(signed[kind])
            rows.append(dict(roi=roi,kind=kind,alpha=alpha,n=len(part),pairs=pairs,blocks=blocks.sum(),
                             span=span,low=low,high=high,contrast=diff,lower=lo,upper=hi,
                             **part[['gray_white','change_from_zero','mae_original']].mean().to_dict()))
        for kind in ['matched','random']:
            total=np.zeros(blocks.shape)
            for t in g.index:
                def arr(a):
                    p=root/roi/t/f'{kind}_{a}.nii.gz'
                    return nib.load(p).get_fdata(dtype=np.float32)
                v=arr(2)-arr(-2)
                v=v.reshape(16,8,16,8,16,8).mean((1,3,5))
                assert np.isfinite(v).all() and np.allclose(v[~blocks],0,atol=1e-6)
                total+=v
            for x,y,z in zip(*np.where(blocks)):
                maps.append(dict(roi=roi,kind=kind,n=len(g),x=x,y=y,z=z,change=total[x,y,z]/len(g)))
    save(pd.DataFrame(rows),c['output']/'summary/latent.csv')
    save(pd.DataFrame(maps),c['output']/'summary/profiles.csv')
    print('FINISHED profiles',flush=True)

if __name__=='__main__':
    c=selected()
    if '--profiles-only' not in sys.argv:
        model=load(c)
        if '--latent-only' not in sys.argv:edits(c,model)
        latent(c,model,20)
        print('FINISHED latent',flush=True)
    profiles(c)
