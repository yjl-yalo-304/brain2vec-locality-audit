"""Registration using the CBICA template, and offline encoder extraction."""
import os
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import nibabel as nib
import numpy as np
import pandas as pd
import torch
from scipy.ndimage import affine_transform
from common import REGIONS,MTC,inputs,folder,save,write_json
from features import fractions,geometry,signature
from encoder import extract

def fslaff(img):
    # FLIRT scaled voxel coordinates use radiological storage.
    m=np.diag([*img.header.get_zooms()[:3],1.])
    if np.linalg.det(img.affine[:3,:3])>0:
        m[0,3]=(img.shape[0]-1)*m[0,0]
        m[0,0]*=-1
    return m

def image(p):
    img=nib.load(p)
    if len(img.shape)!=3 or min(img.shape)<2 or not np.isfinite(img.affine).all() or np.linalg.matrix_rank(img.affine)!=4:
        raise ValueError(f'Invalid geometry: {p}')
    return img

def transform_labels(native,seg,ref,flirt):
    # One interpolation from native SynthSeg to template, accounting for different native grids.
    x=np.linalg.solve(seg.affine,native.affine)@np.linalg.solve(fslaff(native),np.linalg.solve(flirt,fslaff(ref)))
    vals=np.asanyarray(seg.dataobj)
    if not np.isfinite(vals).all() or vals.min()<0 or vals.max()>32767 or not np.array_equal(vals,vals.round()):
        raise ValueError('Noninteger or invalid segmentation')
    return affine_transform(vals.astype(np.int16),x[:3,:3],offset=x[:3,3],output_shape=ref.shape,
                            order=0,mode='constant',prefilter=False)

def resize(reg,labels):
    import torchio as tio
    # Joint scalar-image and label-map transform. LabelMap uses nearest neighbour.
    batch=tio.Subject(t1=tio.ScalarImage(reg),seg=tio.LabelMap(tensor=torch.from_numpy(labels[None]),
                                                               affine=image(reg).affine))
    batch=tio.Resize((128,128,128))(batch)
    x=tio.ZNormalization(masking_method=None)(batch.t1).data.float()
    seg=batch.seg.data[0].numpy().astype(np.int16)
    if not np.allclose(batch.t1.affine,batch.seg.affine,atol=1e-4) or not torch.isfinite(x).all():
        raise ValueError('Resize geometry/intensity mismatch')
    return x,seg,batch.t1.affine

def preview(x,seg,path):
    from PIL import Image,ImageDraw
    a=x[0].numpy()
    target=np.isin(seg,REGIONS[MTC])
    if not target.any():
        raise ValueError('Empty middle temporal label')
    panels=[]
    for axis in range(3):
        idx=int(np.moveaxis(target,axis,0).sum((1,2)).argmax())
        raw=np.rot90(a.take(idx,axis))
        gray=np.clip((raw+1.5)*55,0,255).astype('uint8')
        rgb=np.repeat(gray[...,None],3,axis=2)
        mask=np.rot90(target.take(idx,axis))
        rgb[mask]=.45*rgb[mask]+.55*np.array([255,110,20])
        panel=Image.fromarray(rgb).resize((384,384))
        pen=ImageDraw.Draw(panel,'RGBA')
        for v in range(0,384,24):
            pen.line((0,v,383,v),fill=(50,200,245,75))
            pen.line((v,0,v,383),fill=(50,200,245,75))
        panels.append(np.asarray(panel))
    Image.fromarray(np.hstack(panels)).save(path)

def register(c,r,cohort,d):
    brain,segfile=inputs(c,r,cohort)
    native,seg,ref=map(image,(brain,segfile,c['template']))
    if any(int(seg.header[k]) in (3,4) for k in ('qform_code','sform_code')):
        raise ValueError('Expected native SynthSeg labels')
    with TemporaryDirectory(dir=d) as tmp:
        reg=Path(tmp)/'registered.nii.gz'
        mat=d/'native_to_brain2vec.mat'
        subprocess.run([c['flirt'],'-in',str(brain),'-ref',str(c['template']),'-out',str(reg),
                        '-omat',str(mat),'-dof','12','-interp','trilinear'],
                       check=True,env=dict(os.environ,FSLOUTPUTTYPE='NIFTI_GZ'))
        registered=image(reg)
        if registered.shape!=ref.shape or not np.allclose(registered.affine,ref.affine,atol=.001):
            raise ValueError('FLIRT output grid mismatch')
        matrix=np.loadtxt(mat)
        if matrix.shape!=(4,4) or not np.isfinite(matrix).all() or np.linalg.det(matrix[:3,:3])<=0:
            raise ValueError('Invalid registration')
        mapped=transform_labels(native,seg,ref,matrix)
        x,labels,aff=resize(reg,mapped)
    counts=np.bincount(np.asanyarray(seg.dataobj).astype(int).ravel(),minlength=4000)
    volumes=np.array([counts[l]+counts[h] for l,h in REGIONS.values()])*abs(np.linalg.det(seg.affine[:3,:3]))
    maskfile=brain.with_name('T1_brain_mask_native.nii.gz')
    icv=np.nan
    if maskfile.is_file():
        mask=image(maskfile)
        if mask.shape!=native.shape or not np.allclose(mask.affine,native.affine,atol=.001):
            raise ValueError('Native mask mismatch')
        icv=np.count_nonzero(np.asanyarray(mask.dataobj)>0)*abs(np.linalg.det(mask.affine[:3,:3]))
    return x,labels,aff,volumes,icv

def save_case(c,r,model,d,prepared):
    x,seg,aff,vol,icv=prepared
    preview(x,seg,d/'grid.png')
    nib.save(nib.Nifti1Image(x[0].numpy(),aff),d/'t1.nii.gz')
    nib.save(nib.Nifti1Image(seg,aff),d/'seg.nii.gz')
    occ=fractions(seg)
    cls,u=extract(model,x,c['seed'])
    if not np.isfinite(occ).all():
        raise ValueError('Bad ROI fractions')
    tmp=d/'writing.npz'
    np.savez(tmp,cls=cls.numpy(),tokens=u.numpy(),occ=occ,volumes=vol,icv=icv)
    tmp.replace(d/'tokens.npz')
    return dict(subject=r.subject,t1_id=r.t1_id,signature=signature(c),
                patch_mm=(8*nib.affines.voxel_sizes(aff)).tolist())

def fingerprint(c,r,cohort):
    brain,seg=inputs(c,r,cohort)
    files=[brain,seg,brain.with_name('T1_brain_mask_native.nii.gz')]
    return [[str(p),p.stat().st_size,p.stat().st_mtime_ns] if p.is_file() else [str(p)] for p in files]

def batch(c,cohort,df,model,redo=False,tag=''):
    rows=[]
    errors=[]
    out=c['output']/cohort
    for i,r in enumerate(df.itertuples()):
        d=folder(c,cohort,r.t1_id)
        meta=d/'meta.json'
        print(f'{i+1}/{len(df)} {r.t1_id}',flush=True)
        try:
            d.mkdir(parents=True,exist_ok=True)
            fp=fingerprint(c,r,cohort)
            if meta.exists() and not redo:
                info=json.loads(meta.read_text(encoding='utf-8'))
                if (info['subject']!=r.subject or info['signature']!=signature(c) or info['sources']!=fp):
                    raise ValueError('Inputs or code changed. Inspect and re-extract with --redo')
            else:
                if meta.exists():
                    meta.unlink()
                info=save_case(c,r,model,d,register(c,r,cohort,d))
                write_json(dict(**info,sources=fp),meta)
            with np.load(d/'tokens.npz') as f:
                occ=f['occ']
            for j,roi in enumerate(REGIONS):
                rows.append(dict(subject=r.subject,t1_id=r.t1_id,roi=roi,**geometry(occ[j])[2]))
        except Exception as e:
            print('ERROR',r.t1_id,repr(e),flush=True)
            errors.append(dict(t1_id=r.t1_id,error=repr(e)))
    qc=pd.DataFrame(rows)
    save(qc,out/f'geometry{tag}.csv')
    save(pd.DataFrame(errors,columns=['t1_id','error']),out/f'errors{tag}.csv')
    if len(qc):
        print(qc.groupby('roi').geom_ok.agg(['sum','count']))
    if errors:
        raise RuntimeError(f'{len(errors)} failures. Inspect errors{tag}.csv and rerun to resume')
