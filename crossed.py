"""Crossed intervention and reference-projection audit, training pilot only."""
import sys,os
sys.path.insert(0,os.getcwd())
import numpy as np
import pandas as pd
from common import MTC,SFC,REGIONS,LAYERS,manifest,folder,save,config
from features import cached,reference,geometry,unit,metrics

def cross(a,b,c,d):
    # Rows = intervention, columns = readout. Do not smooth undefined ratios.
    a,b,c,d=np.broadcast_arrays(a,b,c,d)
    if np.min([a,b,c,d])<=0:
        raise ValueError('Cross ratio needs positive responses')
    return .5*(np.log2(a)+np.log2(d)-np.log2(b)-np.log2(c))

def report(p,seed,kind):
    rows=[]
    rng=np.random.default_rng(seed)
    for layer,g in p.groupby('layer'):
        for dose in (.05,.10,.20):
            a=g[(g.experiment=='target')&(g.dose==dose)].set_index('t1_id')
            b=g[(g.experiment=='remote')&(g.dose==dose)].set_index('t1_id').loc[a.index]
            shift=g[g.experiment=='shift_1vox'].set_index('t1_id').loc[a.index]
            noise=g[g.experiment=='noise'].set_index('t1_id').loc[a.index]
            t=a.target_response.to_numpy()
            s=b.remote_response.to_numpy()
            ab=a.remote_response.to_numpy()
            ba=b.target_response.to_numpy()
            valid=np.minimum.reduce([t,s,ab,ba])>0
            assert valid.sum()>=20
            cr=cross(t[valid],ab[valid],ba[valid],s[valid])
            lo,hi=np.quantile(rng.choice(cr,(5000,len(cr))).mean(1),[.025,.975])
            rows.append(dict(kind=kind,layer=layer,dose=dose,n=len(cr),mean_log=cr.mean(),
                    low=lo,high=hi,fold=2**cr.mean(),positive=(cr>0).sum(),
                    tt=np.mean(t),tf=np.mean(ab),ft=np.mean(ba),ff=np.mean(s),
                    shift_ratio=np.median(shift.target_response.to_numpy()[valid]/t[valid]),
                    noise_ratio=np.median(noise.target_response.to_numpy()[valid]/t[valid])))
    return pd.DataFrame(rows)

def projection(c):
    import torch
    from scipy.ndimage import shift
    from encoder import load,extract
    from experiments import scan,change_masks
    model=load(c)
    ref,_,subjects=reference(c)
    rows=[];details=[]
    for r in manifest(c,'pilot').itertuples():
        x,seg,_=scan(folder(c,'pilot',r.t1_id))
        v,_,o,_,_=cached(c,'pilot',r,True)
        reg=[geometry(o[list(REGIONS).index(roi)]) for roi in [MTC,SFC]]
        if not all(row[2]['geom_ok'] for row in reg):
            continue
        # Keep the participant's reference fixed across edits.
        q=unit(ref-v if r.subject in subjects else ref)
        baseline=1.-np.einsum('lpc,lpc->lp',v,q)
        roi_occ=[o[list(REGIONS).index(roi)] for roi in (MTC,SFC)]
        rng=np.random.default_rng(c['seed']+int(r.t1_id[1:]))
        tests=[('shift_1vox',1.,shift(x,(1,0,0),order=1,mode='nearest')),
               ('noise',.01,x+.01*rng.standard_normal(x.shape,dtype=np.float32)*(seg>0))]
        for label,(w,wm) in zip(['target','remote'],change_masks(seg)):
            for dose in (.05,.10,.20):
                tests.append((label,dose,x+dose*w*(np.median(x[wm])-x)))
        for name,dose,img in tests:
            _,t=extract(model,torch.tensor(img[None]),c['seed'])
            change=np.einsum('lpc,lpc->lp',v-t.numpy(),q)
            for l,y in zip(LAYERS,change):
                a,b=[float(y[m]@w) for m,w,_ in reg]
                before=baseline[LAYERS.index(l)]
                for roi,occ,value in zip((MTC,SFC),roi_occ,(a,b)):
                    m0=metrics(occ,before)
                    m1=metrics(occ,before+y)
                    assert abs(m1['D']-m0['D']-value)<1e-7
                    for f in ('D','H','J'):
                        details.append(dict(t1_id=r.t1_id,layer=l,experiment=name,dose=dose,
                                       roi=roi,feature=f,change=m1[f]-m0[f]))
                rows.append(dict(t1_id=r.t1_id,layer=l,experiment=name,dose=dose,
                    target_response=abs(a),remote_response=abs(b),target_signed=a,remote_signed=b))
    detail=pd.DataFrame(details)
    save(detail,c['output']/'pilot/metric_changes.csv')
    results=[]
    for keys,g in detail.groupby(['layer','roi','feature']):
        roi=keys[1]
        local,other=('target','remote') if roi==MTC else ('remote','target')
        d=g.pivot(index='t1_id',columns=['experiment','dose'],values='change').dropna()
        assert len(d)>=20
        u=np.abs(d[local].to_numpy())
        monotone=(np.diff(u,axis=1)>0).all(1).sum()
        for dose in (.05,.10,.20):
            v=d[local,dose].to_numpy()
            a=np.abs(v)
            b=np.abs(d[other,dose].to_numpy())
            diff=a-b
            rng=np.random.default_rng(c['seed'])
            lo,hi=np.quantile(rng.choice(diff,(5000,len(d))).mean(1),[.025,.975])
            results.append(dict(zip(['layer','roi','feature'],keys),dose=dose,n=len(d),signed=v.mean(),
                local=a.mean(),other=b.mean(),monotone=monotone,positive=(diff>0).sum(),delta=diff.mean(),low=lo,high=hi,
                noise=np.abs(d['noise',.01]).mean(),shift=np.abs(d['shift_1vox',1.]).mean()))
    save(pd.DataFrame(results),c['output']/'summary/neighborhood.csv')
    frame=pd.DataFrame(rows)
    save(frame,c['output']/'pilot'/'projection.csv')
    return frame
