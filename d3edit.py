"""Intervene on local block-3 tokens with the frozen checkpoint. All outputs here are private."""
from concurrent.futures import ThreadPoolExecutor
import json,time
import numpy as np
import torch
import torch.nn.functional as F
import pandas as pd
from common import REGIONS,folder,manifest,write_json
from adapt import selected
from features import signature,geometry,unit
from encoder import load
from experiments import scan

TARGETS=('HPC_hippocampus','PRC_precuneus')
DOSE=[-.5,-.25,0.,.25,.5,-.5,.5]
PARITY=np.indices((16,16,16)).sum(axis=0).ravel()%2

def reference3(c):
    rows=manifest(c,'train')
    rows=rows[rows.ref_candidate]
    assert rows.subject.is_unique and set(rows.subject).isdisjoint(manifest(c,'val').subject)
    sig=signature(c)
    def read(r):
        d=folder(c,'train',r.t1_id)
        meta=json.loads((d/'meta.json').read_text())
        assert meta['subject']==r.subject and meta['signature']==sig and meta['t1_id']==r.t1_id
        with np.load(d/'tokens.npz') as f:return unit(f['tokens'][0])
    s=np.zeros((4096,768),np.float64)
    with ThreadPoolExecutor(4) as pool:
        for i,v in enumerate(pool.map(read,rows.itertuples()),1):
            s+=v
            if i%50==0:print(i,'reference',flush=True)
    return unit(s).astype('float32'),len(rows)

def rotate(v,ref,seed):
    # Use double precision for tangent construction. Positive dose increases angle.
    v0=v.double()
    u=F.normalize(v0,dim=-1);r=F.normalize(ref.double(),dim=-1)
    cos=(u*r).sum(-1,keepdim=True).clamp(-1.,1.)
    theta=torch.acos(cos)
    assert torch.all((theta>1e-6)&(theta*1.5<np.pi))
    away=F.normalize(cos*u-r,dim=-1)
    rng=torch.Generator(device=v.device).manual_seed(seed)
    g=torch.randn(v.shape,device=v.device,dtype=torch.float64,generator=rng)
    g=F.normalize(g-(g*u).sum(-1,keepdim=True)*u-(g*away).sum(-1,keepdim=True)*away,dim=-1)
    values=[]
    for i,a in enumerate(DOSE):
        angle=a*theta
        t=away if i<5 else g
        values.append((u*angle.cos()+t*angle.sin())*v0.norm(dim=-1,keepdim=True))
    vals=torch.stack(values).to(v.dtype)
    dist=1-(F.normalize(vals.double(),dim=-1)*r).sum(-1)
    assert torch.all(torch.diff(dist[:5],dim=0)>0)
    torch.testing.assert_close(dist[5],dist[6],rtol=0,atol=1e-6)
    torch.testing.assert_close(vals.norm(dim=-1),v.norm(dim=-1).expand(7,-1),atol=1e-5,rtol=1e-5)
    torch.testing.assert_close(vals[2],v)
    return vals,dist

def early(model,x,hidden=None):
    vec=model.patch_embed(x)+model.pos_embed[:,1:,:]
    ids=None
    if hidden is not None:
        mask=torch.zeros((1,4096),device=x.device)
        mask[0,hidden]=1
        vec,m,ids=model.mask_specific(vec,mask,1.)
        assert torch.equal(m,mask)
    cls=(model.cls_token+model.pos_embed[:,:1,:]).expand(len(x),-1,-1)
    h=torch.cat([cls,vec],dim=1)
    for block in model.blocks[:3]:h=block(h)
    return h,ids

def decode(model,h,ids):
    for block in model.blocks[3:]:h=block(h)
    return model.forward_decoder(model.norm(h),ids.expand(h.shape[0],-1))

def dscore(h,r,idx,w):
    return ((1-(F.normalize(h[:,1+idx],dim=-1)*r[idx]).sum(-1))*w).sum(-1)

@torch.inference_mode()
def one(model,x,occ,ref,seed,check):
    keep,w,info=geometry(occ)
    assert info['geom_ok']
    dev=x.device
    ix=torch.as_tensor(np.flatnonzero(keep),device=dev)
    weights=torch.tensor(w,dtype=torch.float32,device=dev)
    parity=torch.tensor(PARITY[keep],device=dev)
    assert parity.unique().numel()==2
    patches=model.patchify(x)
    base=dscore(early(model,x)[0],ref,ix,weights)
    recon=torch.empty((len(DOSE),len(ix),512),device=dev)
    latent=torch.zeros(len(DOSE),dtype=torch.float64,device=dev)
    qcdiff=0.
    for side in [0,1]:
        hidden=ix[parity==side]
        visible=ix[parity!=side]
        h,ids=early(model,x,hidden)
        pos=ids[0,visible]+1
        assert pos.max()<h.shape[1] and ids[0,hidden].min()>=h.shape[1]-1
        if check:
            # Compare the manual split with the released ground-truth mask path.
            fullmask=patches.new_zeros(patches.shape)
            fullmask[0,hidden]=1
            enc,ma,orig=model.forward_encoder(x,masking_type='ground_truth',mask_ratio=1.,
                                           ground_truth=model.unpatchify(fullmask))
            assert ma.sum()==len(hidden) and ma[0,hidden].all()
            direct=model.forward_decoder(enc,orig)[0,hidden]
        edits,d=rotate(h[0,pos],ref[visible],seed+side)
        latent+=(d*weights[parity!=side]).sum(1)
        for j in range(0,len(edits),2):
            pair=edits[j:j+2]
            z=h.expand(len(pair),-1,-1).clone()
            z[:,pos]=pair
            pred=decode(model,z,ids)[:,hidden]
            recon[j:j+len(pair),parity==side]=pred
        if check:
            qcdiff=max(qcdiff,float((recon[2,parity==side]-direct).abs().max()))
            assert qcdiff<.001
    scores=[]
    for j in range(0,len(recon),2):
        part=recon[j:j+2]
        mixed=patches.expand(len(part),-1,-1).clone()
        mixed[:,ix]=part
        scores.append(dscore(early(model,model.unpatchify(mixed))[0],ref,ix,weights))
    assert torch.isfinite(recon).all() and torch.isfinite(torch.cat(scores)).all()
    return dict(idx=ix.cpu().numpy(),pred=recon.cpu().numpy(),original=base.item(),
                latent=latent.cpu().numpy(),reencoded=torch.cat(scores).cpu().numpy(),
                coverage=info['coverage'],qc=qcdiff)

def main():
    c=selected()
    root=c['output']/'d3edit'
    root.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    model=load(c)
    assert not model.training and len(model.blocks)==12 and not any(p.requires_grad for p in model.parameters())
    rows=manifest(c,'val')
    assert rows.subject.is_unique and len(rows)==65
    meta=dict(signature=signature(c),seed=c['seed'],dose=DOSE,targets=list(TARGETS),n=len(rows))
    if (root/'config.json').exists():assert json.loads((root/'config.json').read_text())==meta
    else:write_json(meta,root/'config.json')
    if not (root/'ref.npy').exists():
        ref,n=reference3(c)
        assert n==259
        np.save(root/'ref.npy',ref)
    ref=torch.from_numpy(np.load(root/'ref.npy')).cuda()
    old=pd.read_csv(c['output']/'index/features.csv')
    old=old[(old.layer==3)&(old.threshold==.1)].set_index(['t1_id','roi'])
    started=time.time()
    for i,r in enumerate(rows.itertuples()):
        d=folder(c,'val',r.t1_id)
        meta=json.loads((d/'meta.json').read_text())
        assert meta['subject']==r.subject and meta['signature']==signature(c)
        x=torch.from_numpy(scan(d)[0][None,None]).cuda()
        with np.load(d/'tokens.npz') as f:occ=f['occ']
        for k,roi in enumerate(TARGETS):
            dst=root/roi/(r.t1_id+'.npz')
            if dst.exists():continue
            dst.parent.mkdir(exist_ok=True)
            result=one(model,x,occ[list(REGIONS).index(roi)],ref,c['seed']+i*100+10*k,i==0)
            err=abs(result['original']-old.loc[(r.t1_id,roi),'D'])
            assert err<1.e-5
            tmp=dst.with_suffix('.pending.npz')
            np.savez(tmp,**result,cache_error=err)
            tmp.replace(dst)
        if i<2 or (i+1)%5==0:print(f'{i+1}/{len(rows)} D3 subjects',round(time.time()-started,1),flush=True)
    print('FINISHED D3 interventions',flush=True)
if __name__=='__main__':main()
