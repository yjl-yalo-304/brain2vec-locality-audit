"""Position-specific controls and bilateral ROI summaries. No PET input."""
import numpy as np
import pandas as pd
from common import REGIONS,LAYERS,folder,manifest,save,sha,write_json
import json

def unit(x):
    n=np.linalg.norm(x,axis=-1,keepdims=True)
    if not np.isfinite(n).all() or (n<1e-8).any():
        raise ValueError('Invalid zero or nonfinite embedding')
    return x/n

def fractions(seg):
    def counts(label):
        return (seg==label).reshape(16,8,16,8,16,8).mean(axis=(1,3,5)).reshape(-1)
    return np.array([[counts(v) for v in pair] for pair in REGIONS.values()])

def geometry(both,q=.1):
    occ=both.sum(0)
    keep=occ>=q
    n=int(keep.sum())
    if not n:
        return keep, np.array([]),dict(npatch=0,neff=0.,coverage=0.,purity=0.,bilateral=False,geom_ok=False)
    w=occ[keep]/occ[keep].sum()
    coverage=occ[keep].sum()/occ.sum()
    bilateral=bool((both[:,keep].sum(1)>0).all())
    neff=1/(w@w)
    return keep,w,dict(npatch=n,neff=neff,coverage=coverage,purity=w@occ[keep],bilateral=bilateral,
                       geom_ok=bool(neff>=3-1e-8 and bilateral and coverage>=.50))

def metrics(both,dist,q=.1):
    keep,w,info=geometry(both,q)
    out=dict(**info,D=np.nan,H=np.nan,J=np.nan,pairs=0)
    if not len(w):
        return out
    x=dist[keep].astype(float)
    out['D']=w@x
    out['H']=np.sqrt(w@((x-out['D'])**2))
    # Use face-adjacent positions only, never join left to right.
    grid=np.arange(4096).reshape(16,16,16)
    a,b=np.concatenate([np.stack((g[:-1].ravel(),g[1:].ravel()))
                         for g in (np.moveaxis(grid,i,0) for i in range(3))],axis=1)
    sides=both.argmax(0)
    valid=keep[a]&keep[b]&(sides[a]==sides[b])
    out['pairs']=int(valid.sum())
    if valid.sum()>=3:
        a,b=a[valid],b[valid]
        occ=both.sum(0)
        out['J']=np.average(abs(dist[a]-dist[b]),weights=occ[a]*occ[b])
    return out

def cached(c,cohort,r,include_vol=False):
    d=folder(c,cohort,r.t1_id)
    meta=json.loads((d/'meta.json').read_text(encoding='utf-8'))
    if (meta['subject']!=r.subject or meta['t1_id']!=r.t1_id
        or meta['signature']!=signature(c)):
        raise ValueError(f'Incompatible cache {d}')
    with np.load(d/'tokens.npz',allow_pickle=False) as f:
        if f['cls'].shape!=(768,) or f['occ'].shape!=(len(REGIONS),2,4096):
            raise ValueError(f'Invalid cache layout: {d}')
        vec=unit(f['tokens'].astype('float32'))
        if vec.shape!=(3,4096,768):
            raise ValueError(f'Invalid token layout: {d}')
        cls=unit(f['cls'])
        if include_vol:
            return vec,cls,f['occ'],f['volumes'],float(f['icv'])
        return vec,cls

def signature(c):
    if '_signature' not in c:
        from common import BASE
        sources=[c['repo']/f'Brain2Vec/models/{n}.py' for n in ('brain2vec','utils')]
        sources.extend(BASE/n for n in ('encoder.py','imaging.py','features.py'))
        c['_signature']=[c['weight_sha256'],c['template_sha256'],c['seed']]+[sha(p) for p in sources]
    return c['_signature']

def reference(c):
    ref=manifest(c,'train')
    ref=ref[ref.ref_candidate]
    if len(ref)<2:
        raise ValueError('Not enough training references')
    vec=np.zeros((3,4096,768),np.float64)
    cls=np.zeros(768,np.float64)
    subjects={}
    for r in ref.itertuples():
        v,g=cached(c,'train',r)
        vec+=v
        cls+=g
        subjects[r.subject]=r
    return vec,cls,subjects

def distances(vec,cls,ref,global_ref,own=None):
    if own is not None:
        ref=ref-own[0]
        global_ref=global_ref-own[1]
    d=1-np.einsum('lpc,lpc->lp',vec,unit(ref)).clip(-1,1)
    return d,1-np.clip(cls@unit(global_ref),-1,1)

def score(c,cohort):
    ref,glob,subjects=reference(c)
    out=c['output']/cohort
    data=manifest(c,cohort)
    rows=[]
    write_json(dict(status='incomplete'),out/'features.json')
    for r in data.itertuples():
        vec,cls,occ,vol,icv=cached(c,cohort,r,True)
        other=subjects.get(r.subject)
        own=None
        if other is not None:
            own=(vec,cls) if other.t1_id==r.t1_id and cohort!='abeta' else cached(c,'train',other)
        d,G=distances(vec,cls,ref,glob,own)
        if not rows or len(rows)%(54*25)==0:
            print('Scoring',len(rows)//54+1,'/',len(data),flush=True)
        target=out/'maps'
        target.mkdir(parents=True,exist_ok=True)
        np.save(target/(r.t1_id+'.npy'),d.reshape(3,16,16,16).astype('float32'))
        for j,roi in enumerate(REGIONS):
            for i,layer in enumerate(LAYERS):
                for q in (.05,.10,.20):
                    rows.append(dict(subject=r.subject,t1_id=r.t1_id,pet_id=r.pet_id,roi=roi,layer=layer,
                        threshold=q,G=G,ref_n=len(subjects)-int(own is not None),volume_mm3=vol[j],icv_mm3=icv,
                        **metrics(occ[j],d[i],q)))
    save(pd.DataFrame(rows),out/'features.csv')
    write_json(dict(reference={s:r.t1_id for s,r in subjects.items()},signature=signature(c),
                    manifest=data.t1_id.tolist()),out/'features.json')
    print('Scored',len(data),'T1 scans;',len(subjects),'training reference subjects')
