"""Restore selected weights, then encode unmasked T1s at blocks 3, 6 and 12."""
import sys,json,os
from concurrent.futures import ThreadPoolExecutor
from collections import deque
import numpy as np
import pandas as pd
import torch
from common import config,folder,manifest,REGIONS,KEY,sha,save,write_json
from finetune import source,read_input
from encoder import load,extract
from features import signature,geometry
from score_many import score_many

def selected(run=None):
    c=config()
    if run is None:
        candidates={k:json.loads((c['output']/k/'selected.json').read_text())['val'] for k in ('fit','lower') if (c['output']/k/'selected.json').is_file()}
        run=min(candidates,key=candidates.get)
        print('SELECTED',run,candidates,flush=True)
    path=c['output']/run
    choice=json.loads((path/'selected.json').read_text())
    h=json.loads((path/'hyperparameters.json').read_text())
    assert h['source_hash']==c['weight_sha256'] and h['mask']==.75
    c.update(weights=path/'best.safetensors',weight_sha256=choice['sha256'])
    return c

def encode_all(c,k):
    src=source(c)
    model=load(c)
    torch.set_num_threads(1)
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    sig=signature(c)
    rows=manifest(c,k)
    def read(r):
        a=folder(src,k,r.t1_id)
        b=folder(c,k,r.t1_id)
        b.mkdir(parents=True,exist_ok=True)
        meta=json.loads((a/'meta.json').read_text())
        assert meta['subject']==r.subject and meta['t1_id']==r.t1_id
        assert meta['signature'][1]==c['template_sha256']
        meta.update(signature=sig)
        for f in ['t1.nii.gz','seg.nii.gz']:
            assert (a/f).is_file()
            if not (b/f).exists():
                (b/f).symlink_to(a/f)
            assert (b/f).samefile(a/f)
        if (b/'meta.json').exists():
            if json.loads((b/'meta.json').read_text())!=meta or not (b/'tokens.npz').exists():
                raise RuntimeError('Cache fingerprint mismatch')
            return None
        import nibabel as nib
        x=nib.load(a/'t1.nii.gz').get_fdata(dtype=np.float32)
        with np.load(a/'tokens.npz') as z:
            aux={v:z[v] for v in ['occ','volumes','icv']}
        return torch.from_numpy(np.ascontiguousarray(x[None])),aux,b,meta
    def commit(b,aux,meta,cl,u):
        tmp=b/'pending.npz'
        np.savez(tmp,cls=cl.numpy(),tokens=u.numpy(),**aux)
        tmp.replace(b/'tokens.npz')
        write_json(meta,b/'meta.json')
    writes=deque()
    pending=deque()
    it=iter(rows.itertuples())
    with ThreadPoolExecutor(6) as readers,ThreadPoolExecutor(4) as writers:
        for i in range(len(rows)):
            while len(pending)<12:
                r=next(it,None)
                if r is None:break
                pending.append(readers.submit(read,r))
            z=pending.popleft().result()
            if z is not None:
                x,aux,b,meta=z
                cl,u=extract(model,x,c['seed'])
                if i==0:
                    cl2,u2=extract(model,x,c['seed']+1)
                    delta=(u2-u).abs().max().item()
                    assert delta<.001 and (cl2-cl).abs().max()<.001
                    print('ORDER',k,delta,flush=True)
                writes.append(writers.submit(commit,b,aux,meta,cl,u))
                if len(writes)>=8:writes.popleft().result()
            if (i+1)%50==0 or i+1==len(rows):
                print(f'{i+1}/{len(rows)} encoded {k}',flush=True)
        for w in writes:w.result()

def subsets(c):
    base=c['output']/'all'
    meta=json.loads((base/'features.json').read_text())
    x=pd.read_csv(base/'features.csv')
    assert meta['signature']==signature(c)
    for k in ('train','index'):
        sub=manifest(c,k)
        m=sub[KEY].merge(x,on=KEY,validate='one_to_many')
        assert len(m)==len(sub)*54
        out=c['output']/k
        save(m,out/'features.csv')
        write_json(dict(meta,manifest=sub.t1_id.tolist()),out/'features.json')
        (out/'maps').mkdir(exist_ok=True)
        for t in sub.t1_id:
            path=out/'maps'/(t+'.npy')
            orig=base/'maps'/path.name
            if not path.exists():path.symlink_to(orig)
            assert path.samefile(orig)

if __name__=='__main__':
    c=selected()
    for k in sys.argv[1:]:
        assert k in ('all','abeta')
        encode_all(c,k)
        score_many(c,k,6)
        if k=='all':subsets(c)
        print('FINISHED',k,flush=True)
