"""Local CBICA Brain2Vec checkpoint, no downloads or fallback weights."""
import sys
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from common import verify, write_json

def load(c):
    verify(c)
    sys.path.insert(0,str(c['repo']))
    from Brain2Vec.models import brain2vec
    if not str(brain2vec.__file__).startswith(str(c['repo'])):
        raise ImportError('Unexpected Brain2Vec import')
    torch.set_num_threads(c['threads'])
    torch.manual_seed(c['seed'])
    device=c['device']
    if device=='auto':
        device='cuda' if torch.cuda.is_available() else 'cpu'
    model=brain2vec.brain2vec_base_patch8_dec512d8b(img_size=128)
    model.load_state_dict(load_file(str(c['weights']),device='cpu'),strict=True)
    return model.eval().requires_grad_(False).to(device)

def restore(x,ids):
    x=x[:,1:,:].float()
    if x.shape[1:]!=(4096,768) or x.shape[:2]!=ids.shape:
        raise ValueError('Expected 4096 patches and 768 channels')
    if not torch.equal(ids.sort(dim=1).values,torch.arange(4096,device=x.device).expand_as(ids)):
        raise ValueError('Bad ids_restore')
    return x.gather(1,ids.unsqueeze(-1).expand_as(x))

@torch.inference_mode()
def extract(model,volume,seed):
    if volume.shape!=(1,128,128,128) or not torch.isfinite(volume).all():
        raise ValueError('Expected one finite preprocessed T1')
    torch.manual_seed(seed)
    image=volume[None].to(model.cls_token.device,dtype=torch.float32)
    results={}
    def capture(layer):
        def hook(module,inputs,out):
            results[layer]=out.detach().clone()
        return hook
    handles=[model.blocks[k-1].register_forward_hook(capture(k)) for k in (3,6)]
    try:
        final,mask,ids=model.forward_encoder(image,mask_ratio=0.)
    finally:
        for h in handles:
            h.remove()
    if mask.any():
        raise ValueError('Masked tokens during inference')
    results[12]=final
    u=torch.stack([restore(results[k],ids)[0] for k in (3,6,12)])
    if not torch.isfinite(u).all() or not torch.isfinite(final).all():
        raise ValueError('Nonfinite model output')
    return final[0,0].float().cpu(), F.normalize(u,dim=-1).cpu()

@torch.inference_mode()
def decode(model,x,mask,direction=None,alpha=0.):
    device=model.cls_token.device
    x=x[None].to(device)
    enc,m,idx=model.forward_encoder(x,masking_type='ground_truth',mask_ratio=1.,
                                    ground_truth=mask[None].float().to(device))
    if not (0<m.sum()<4096):
        raise ValueError('Empty or full reconstruction mask')
    cls=enc[0,0].clone().cpu()
    if direction is None:
        return cls
    enc[0,0]+=alpha*direction.to(device)
    pred=model.forward_decoder(enc,idx)
    mix=torch.where(m.bool().unsqueeze(-1),pred,model.patchify(x))
    return model.unpatchify(mix)[0].cpu()

def smoke(c):
    import torchio as tio
    import timm
    model=load(c)
    from Brain2Vec.dataloader.loader import NiftiLoader
    ds=NiftiLoader(mode='inference',in_dir=str(c['template'].parent),data_augmentation=False)
    x,_=ds[ds.mrids.index(c['template'].name)]
    x=x.float()
    cls,u=extract(model,x,1)
    cls2,v=extract(model,x,2)
    direct=model.forward_encoder(x[None].to(model.cls_token.device),mask_ratio=0.)[0][0,0].cpu()
    diff=(u-v).abs().amax(dim=(1,2))
    mask=torch.zeros_like(x)
    mask[:,56:72,56:72,56:72]=1
    recon=decode(model,x,mask,torch.zeros_like(cls))
    report=dict(input='CBICA template only',device=str(model.cls_token.device),
                weights=c['weight_sha256'],strict=True,state_tensors=len(model.state_dict()),
                torch=torch.__version__,timm=timm.__version__,torchio=tio.__version__,
                patches=list(u.shape),max_patch_delta=diff.tolist(),
                max_cls_delta=float((cls-cls2).abs().max()),direct_cls_delta=float((cls-direct).abs().max()),
                decoder_shape=list(recon.shape))
    print(report,flush=True)
    if (diff.max()>1e-3 or not torch.allclose(cls,cls2,atol=.001,rtol=.001)
        or not torch.allclose(cls,direct,atol=.001,rtol=.001)
        or not torch.isfinite(recon).all() or recon.shape!=x.shape):
        raise RuntimeError('Template smoke test failed')
    write_json(report,c['output']/'smoke.json')
