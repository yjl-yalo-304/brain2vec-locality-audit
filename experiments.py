"""T1-only sensitivity and masked latent manipulation experiments."""
import numpy as np
import nibabel as nib
import pandas as pd
import torch
from scipy.ndimage import gaussian_filter, binary_dilation, shift
from common import LAYERS, MTC, SFC, REGIONS, folder, save, manifest, KEY
from encoder import extract,decode
from features import fractions,geometry,cached

def scan(d):
    im=nib.load(d/'t1.nii.gz')
    x=im.get_fdata(dtype=np.float32)
    seg=np.asanyarray(nib.load(d/'seg.nii.gz').dataobj)
    return x,seg,im.affine

def change_masks(seg):
    # Same number of target and control voxels, within the left hemisphere.
    a=seg==REGIONS[MTC][0]
    b=seg==REGIONS[SFC][0]
    n=min(a.sum(),b.sum())
    if n<20:
        raise ValueError('Too few voxels for paired perturbation')
    result=[]
    for mask in (a,b):
        if mask.sum()!=n:
            points=np.argwhere(mask)
            order=np.argsort(((points-points.mean(0))**2).sum(1))[:n]
            mask=np.zeros_like(mask)
            mask[tuple(points[order].T)]=True
        wm=binary_dilation(mask,iterations=4)&(seg==2)
        if wm.sum()<10:
            raise ValueError('Insufficient adjacent left white matter')
        w=gaussian_filter(mask.astype(np.float32),.65)*mask
        result.append((w/w.max(),wm))
    return result

def perturb(c,model,data):
    rows=[]
    for r in data.itertuples():
        d=folder(c,'pilot',r.t1_id)
        print('Perturb',len(rows)//27+1,flush=True)
        x,seg,_=scan(d)
        occ=fractions(seg)
        a=occ[list(REGIONS).index(MTC),0]
        b=occ[list(REGIONS).index(SFC),0]
        if not (a.sum() and b.sum()):
            raise ValueError('Missing perturbation ROI')
        orig,_=cached(c,'pilot',r)
        rng=np.random.default_rng(c['seed']+int(r.t1_id[1:]))
        tests=[('repeat',0.,x),('shift_1vox',1.,shift(x,(1,0,0),order=1,mode='nearest')),
               ('noise',.01,x+.01*rng.standard_normal(x.shape,dtype=np.float32)*(seg>0))]
        for name,(w,white) in zip(('target','remote'),change_masks(seg)):
            for dose in (.05,.10,.20):
                tests.append((name,dose,x+dose*w*(np.median(x[white])-x)))
        # Repeat uses a different seed to test correct restoration.
        for name,dose,img in tests:
            _,tokens=extract(model,torch.tensor(img[None]),c['seed']+int(name=='repeat'))
            delta=(.5*(tokens.numpy()-orig)**2).sum(-1)
            for layer,dist in zip(LAYERS,delta):
                rows.append(dict(t1_id=r.t1_id,layer=layer,experiment=name,dose=dose,
                                 target_response=np.average(dist,weights=a),remote_response=np.average(dist,weights=b)))
    out=c['output']/'pilot'
    df=pd.DataFrame(rows)
    save(df,out/'perturbations.csv')
    df['difference']=df.target_response-df.remote_response
    rng=np.random.default_rng(c['seed'])
    results=[]
    for key,g in df.groupby(['layer','experiment','dose']):
        y=g.difference.to_numpy()
        low,high=np.quantile(rng.choice(y,size=(2000,len(y))).mean(1),[.025,.975])
        results.append(dict(zip(['layer','experiment','dose'],key),n=len(y),mean_difference=y.mean(),
                            low=low,high=high,target=g.target_response.mean(),remote=g.remote_response.mean()))
    save(pd.DataFrame(results),out/'perturbation_summary.csv')
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    fig,ax=plt.subplots()
    for layer in LAYERS:
        d=df[(df.layer==layer)&(df.experiment.isin(['target','repeat']))].groupby('dose').difference.mean()
        ax.plot(d.index*100,d.values,'o-',label=str(layer))
    ax.legend(title='Layer')
    ax.set(xlabel='Target contrast perturbation (%)',ylabel='MTC minus SFC response')
    fig.tight_layout()
    fig.savefig(out/'dose_response.png',dpi=160)
    plt.close(fig)

def latent(c,model,limit):
    """Matched training extremes, identical patch mask. No access to PET outcomes."""
    from scipy.optimize import linear_sum_assignment
    out=c['output']/'latent'
    from analysis import feature_table
    train,f=feature_table(c,'train')
    f=f[(f.roi==MTC)&(f.layer==6)&(f.threshold==.1)&f.geom_ok]
    train=train.merge(f,on=KEY,validate='one_to_one')
    if len(train)<20:
        raise ValueError('Need >=20 training cases with eligible MTC')
    if c['site_table']:
        train=train.merge(pd.read_csv(c['site_table'],dtype={'site':str}),on='t1_id',validate='one_to_one')
    train=train.sort_values('D',kind="stable")
    n=len(train)//4
    low,high=train.head(n),train.tail(n)
    cost=0.
    for k in ('age','volume_mm3'):
        cost=cost+abs(low[k].to_numpy()[:,None]-high[k].to_numpy())/max(train[k].std(),1e-8)
    for k in ('sex','site'):
        if k in train:
            cost+=(low[k].to_numpy()[:,None]!=high[k].to_numpy())*1e5
    i,j=linear_sum_assignment(cost)
    keep=cost[i,j]<2.5
    lo,hi=low.iloc[i[keep]],high.iloc[j[keep]]
    if len(lo)<3:
        raise ValueError('Too few matched pairs')
    save(pd.DataFrame(dict(low=lo.t1_id.values,high=hi.t1_id.values,cost=cost[i[keep],j[keep]])),out/'pairs.csv')
    chosen=pd.concat([lo,hi])
    for roi in (MTC,SFC):
        index=list(REGIONS).index(roi)
        occupancy=[]
        for t in chosen.t1_id:
            with np.load(folder(c,'train',t)/'tokens.npz') as f:
                occupancy.append(f['occ'][index].sum(0))
        blocks=np.mean(occupancy,0)>=.1
        if not blocks.any():
            raise ValueError('Empty common mask')
        mask=torch.from_numpy(blocks.reshape(1,16,16,16))
        for axis in (1,2,3):
            mask=mask.repeat_interleave(8,axis)
        values=[]
        for r in chosen.itertuples():
            x,_,_=scan(folder(c,'train',r.t1_id))
            values.append(decode(model,torch.from_numpy(x[None]),mask))
        vals=torch.stack(values)
        direction=vals[len(lo):].mean(0)-vals[:len(lo)].mean(0)
        rnd=torch.randn(768,generator=torch.Generator().manual_seed(c['seed']))
        rnd=rnd*(direction.norm()/rnd.norm())
        np.savez(out/(roi+'.npz'),direction=direction.numpy(),random=rnd.numpy(),blocks=blocks)
        rows=[]
        for r in manifest(c,'val').head(limit).itertuples():
            x,seg,aff=scan(folder(c,'val',r.t1_id))
            x=torch.from_numpy(x[None])
            md=out/roi/r.t1_id
            md.mkdir(parents=True,exist_ok=True)
            nib.save(nib.Nifti1Image(mask[0].numpy().astype('uint8'),aff),md/'mask.nii.gz')
            base=decode(model,x,mask,direction,0.)
            target=mask[0].numpy() & np.isin(seg,REGIONS[roi])
            if not target.any():
                raise ValueError('Common mask misses ROI')
            white=binary_dilation(target,iterations=4)&np.isin(seg,[2,41])
            for kind,v in [('matched',direction),('random',rnd)]:
                for a in (-2.,-1.,0.,1.,2.):
                    rec=decode(model,x,mask,v,a)
                    arr=rec[0].numpy()
                    nib.save(nib.Nifti1Image(arr,aff),md/f'{kind}_{a:g}.nii.gz')
                    rows.append(dict(t1_id=r.t1_id,kind=kind,alpha=a,
                        mae_original=float((rec-x).abs()[mask].mean()),
                        change_from_zero=float((rec-base).abs()[mask].mean()),
                        gray_white=float(arr[white].mean()-arr[target].mean()) if white.any() else np.nan))
        save(pd.DataFrame(rows),out/roi/'recon_qc.csv')
