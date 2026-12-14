"""T1-only adaptation. All tensors and participant-level files stay in private storage."""
import argparse,os,json,time,random
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import nibabel as nib
import torch
from safetensors.torch import save_file
from common import config,manifest,folder,write_json,save,sha
from encoder import load

def source(c):
    return dict(c,output=Path(c['cache_root']).resolve())

def split_check(c):
    d=manifest(c,'all')
    a=manifest(c,'abeta')
    assert d.groupby('subject').split.nunique().max()==1
    assert not d.t1_id.duplicated().any()
    for k in ['subject','t1_id']:
        parts=[set(d.loc[d.split==s,k]) for s in ('train','val','test')]
        assert sum(map(len,parts))==len(set.union(*parts))
    joint=a.merge(d[['subject','t1_id']],on='t1_id',suffixes=('_a','_t'))
    assert joint.subject_a.eq(joint.subject_t).all()
    separate=a[~a.subject.isin(d.subject)]
    assert not set(separate.t1_id)&set(d.t1_id)
    info=dict(index=manifest(c,'index').split.value_counts().to_dict(),repeated_pairs=len(d),
              abeta=len(a),distinct_abeta=len(separate),common_scans=len(joint),
              overlap_by_tau_split=a.merge(d[['subject','split']].drop_duplicates(),on='subject',suffixes=('_a','_t')).split_t.value_counts().to_dict())
    print('SPLITS',info,flush=True)
    write_json(info,c['output']/'splits.json')

def read_input(src,r):
    d=folder(src,'index',r.t1_id)
    meta=json.loads((d/'meta.json').read_text())
    assert meta['subject']==r.subject and meta['t1_id']==r.t1_id
    x=nib.load(d/'t1.nii.gz').get_fdata(dtype=np.float32)
    assert x.shape==(128,128,128) and np.isfinite(x).all() and abs(x.std()-1)<.01
    return torch.from_numpy(np.ascontiguousarray(x[None]))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--epochs',type=int,default=12)
    p.add_argument('--batch',type=int,default=2)
    p.add_argument('--patience',type=int,default=3)
    p.add_argument('--lr',type=float,default=1.e-5)
    p.add_argument('--run',default='fit')
    args=p.parse_args()
    c=config()
    seed=c['seed']
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    out=c['output']/args.run
    out.mkdir(exist_ok=False,parents=True)
    split_check(c)
    src=source(c)
    model=load(c)
    assert torch.cuda.is_available() and not model.norm_pix_loss
    model.requires_grad_(True)
    for t in (model.pos_embed,model.decoder_pos_embed):
        t.requires_grad_(False)
    weights=[v for v in model.parameters() if v.requires_grad]
    opt=torch.optim.AdamW(weights,lr=args.lr,weight_decay=.05)
    mode=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    scaler=torch.amp.GradScaler('cuda',enabled=mode==torch.float16)
    write_json(dict(**vars(args),seed=seed,amp=str(mode),trainable=sum(v.numel() for v in weights),
              source_hash=c['weight_sha256'],mask=.75,decay=.05,min_delta=1.e-5,clip=1.,
              gpu=torch.cuda.get_device_name(),torch=torch.__version__),out/'hyperparameters.json')
    sets={}
    for k in ['train','val']:
        table=manifest(c,k)
        with ThreadPoolExecutor(6) as pool:
            sets[k]=list(pool.map(lambda r:read_input(src,r),table.itertuples()))
        print('LOADED',k,len(sets[k]),flush=True)
    def objective(img):
        with torch.autocast('cuda',dtype=mode):
            latent,m,idx=model.forward_encoder(img,mask_ratio=.75)
            pred=model.forward_decoder(latent,idx)
        assert torch.all(m.sum(1)==3072) and latent.size(1)==1025
        loss=model.forward_loss(img,pred.float(),m)
        if not torch.isfinite(loss):
            raise FloatingPointError('Invalid reconstruction loss')
        return loss
    @torch.no_grad()
    def validation():
        model.eval()
        torch.manual_seed(seed+700)
        t=0.
        for i in range(0,len(sets['val']),args.batch):
            img=torch.stack(sets['val'][i:i+args.batch]).cuda()
            t+=objective(img).item()*len(img)
        return t/len(sets['val'])
    init=validation()
    print('INIT',init,flush=True)
    records=[dict(epoch=0,val=init,steps=0,train=np.nan,seconds=0)]
    save(pd.DataFrame(records),out/'history.csv')
    best=float('inf')
    bestepoch=0
    old=model.patch_embed.conv.weight.detach().clone()
    olddec=model.decoder_pred.weight.detach().clone()
    for epoch in range(1,args.epochs+1):
        start=time.monotonic()
        torch.manual_seed(seed+epoch)
        model.train()
        tr=sets['train']
        order=torch.randperm(len(tr)).tolist()
        running=0.
        steps=0
        for i in range(0,len(tr),args.batch):
            img=torch.stack([tr[j] for j in order[i:i+args.batch]]).cuda()
            opt.zero_grad(set_to_none=True)
            loss=objective(img)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gn=torch.nn.utils.clip_grad_norm_(weights,1.)
            if mode==torch.bfloat16 and not torch.isfinite(gn):
                raise FloatingPointError('Invalid gradient')
            scaler.step(opt)
            scaler.update()
            running+=float(loss.detach())*len(img)
            steps+=int(torch.isfinite(gn))
            if i%100==0:
                print('STEP',epoch,i,len(tr),round(time.monotonic()-start,1),flush=True)
        val=validation()
        enc=float((model.patch_embed.conv.weight.detach()-old).norm())
        dec=float((model.decoder_pred.weight.detach()-olddec).norm())
        assert enc>0 and dec>0 and steps>=.95*((len(tr)+args.batch-1)//args.batch)
        row=dict(epoch=epoch,train=running/len(tr),val=val,steps=steps,seconds=time.monotonic()-start,
                 enc_shift=enc,decoder_shift=dec,peak_gb=torch.cuda.max_memory_allocated()/1.e9)
        print('EPOCH',json.dumps(row),flush=True)
        records.append(row)
        save(pd.DataFrame(records),out/'history.csv')
        if val<best-1.e-5:
            best,bestepoch=val,epoch
            temp=out/'saving.safetensors'
            save_file({k:v.detach().cpu().contiguous() for k,v in model.state_dict().items()},str(temp))
            temp.replace(out/'best.safetensors')
        if epoch-bestepoch>=args.patience:
            break
    summary=dict(epoch=bestepoch,val=best,initial=init,ran=epoch,sha256=sha(out/'best.safetensors'))
    write_json(summary,out/'selected.json')
    print('FINISHED',summary,flush=True)
if __name__=='__main__':
    main()
