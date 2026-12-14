"""Paired group summaries and template-plane averages of D3 interventions."""
from pathlib import Path
import numpy as np
import pandas as pd
import nibabel as nib
from scipy.ndimage import binary_dilation
from scipy.stats import ttest_1samp,spearmanr
from statsmodels.stats.multitest import multipletests
TARGETS=('HPC_hippocampus','PRC_precuneus')
DOSE=[-.5,-.25,0.,.25,.5,-.5,.5]
from common import manifest,folder,REGIONS,save
from common import config
def scan(d):
    img=nib.load(d/'t1.nii.gz')
    return img.get_fdata(dtype=np.float32),np.asanyarray(nib.load(d/'seg.nii.gz').dataobj),img.affine
from benchmark import glcm

def paste(x,idx,values):
    out=x.copy()
    grid=out.reshape(16,8,16,8,16,8).transpose(0,2,4,1,3,5)
    grid[np.unravel_index(idx,(16,16,16))]=values.reshape(-1,8,8,8)
    return out

def stats(x,m,white):
    g=glcm(x,m)
    return dict(contrast=g['contrast'],entropy=g['entropy'],intensity=x[m].mean(),
                gap=x[white].mean()-x[m].mean())

def main():
    c=config()
    root=c['output']/'d3edit'
    records=[];quality=[];maps=[]
    ids=manifest(c,'val').t1_id.tolist()
    assert len(set(ids))==len(ids)==65
    for roi in TARGETS:
        # One coronal plane per ROI by largest summed anatomical area, not by response.
        area=np.zeros(128)
        for t in ids:
            d=folder(c,'val',t)
            seg=nib.load(d/'seg.nii.gz')
            axes=nib.aff2axcodes(seg.affine)
            assert axes[1] in ('P','A') and axes[0] in ('L','R') and axes[2] in ('S','I')
            area+=np.isin(np.asarray(seg.dataobj),REGIONS[roi]).sum(axis=(0,2))
        plane=int(area.argmax())
        images=np.zeros((9,128,128),float)
        for i,t in enumerate(ids):
            x,s,aff=scan(folder(c,'val',t))
            assert nib.aff2axcodes(aff)==axes
            m=np.isin(s,REGIONS[roi])
            white=binary_dilation(m,iterations=3)&np.isin(s,[2,41])
            assert white.any()
            with np.load(root/roi/(t+'.npz')) as z:
                idx=z['idx'];pred=z['pred'];base=z['original'].item()
                mask=paste(np.zeros_like(m),idx,np.ones((len(idx),512),bool))
                np.testing.assert_allclose(mask[m].mean(),z['coverage'],atol=1e-6)
                assert len(np.unique(idx))==len(idx) and mask.sum()==len(idx)*512
                images[0]+=x[:,plane,:]
                images[1]+=m[:,plane,:]
                zero=paste(x,idx,pred[2])
                quality.append(dict(roi=roi,t1_id=t,coverage=z['coverage'].item(),blocks=len(idx),
                    qc=z['qc'].item(),cache_error=z['cache_error'].item(),mae=np.abs(zero[mask]-x[mask]).mean(),
                    mae_roi=np.abs(zero[m]-x[m]).mean(),original=base,neutral=z['reencoded'][2],
                    monotone=int((np.diff(z['reencoded'][:5])>0).all()),latent_mono=int((np.diff(z['latent'][:5])>0).all()),
                    primary=np.abs(pred[4]-pred[0]).mean(),control=np.abs(pred[6]-pred[5]).mean()))
                records.append(dict(roi=roi,t1_id=t,arm='input',dose=0,latent=base,reencoded=base,
                                    shift=0,**stats(x,m,white)))
                for j,dose in enumerate(DOSE):
                    y=paste(x,idx,pred[j])
                    images[2+j]+=y[:,plane,:]
                    records.append(dict(roi=roi,t1_id=t,arm='radial' if j<5 else 'tangent',dose=dose,
                              latent=z['latent'][j],reencoded=z['reencoded'][j],
                              shift=np.abs(pred[j]-pred[2]).mean(),**stats(y,m,white)))
            if (i+1)%20==0:print(i+1,'readouts',roi,flush=True)
        images/=len(ids)
        # x increases toward anatomical left and z increases superiorly.
        if axes[0]=='R':images=images[:,::-1,:]
        if axes[2]=='I':images=images[:,:,::-1]
        xx,zz=np.indices((128,128))
        maps.append(pd.DataFrame(dict(roi=roi,n=len(ids),plane=plane,x=xx.ravel(),z=zz.ravel(),
            **{key:v.ravel() for key,v in zip(['input','occupancy','near','nearhalf','neutral','farhalf','far',
                                            'controlminus','controlplus'],images)})))
    a=pd.DataFrame(records);q=pd.DataFrame(quality)
    save(a,root/'private_readouts.csv')
    save(q,root/'private_quality.csv')
    assert not a.isna().any().any() and len(a)==65*2*8
    out=root/'group'
    save(pd.concat(maps,ignore_index=True),out/'slices.csv')
    z=a.groupby(['roi','arm','dose'],as_index=False).mean(numeric_only=True)
    z['n']=len(ids)
    save(z,out/'means.csv')
    checks=[];test=[]
    for roi,part in q.groupby('roi'):
        checks.append(dict(roi=roi,n=len(part),mean_blocks=part.blocks.mean(),mean_coverage=part.coverage.mean(),
               max_qc=part.qc.max(),max_cache=part.cache_error.max(),mae=part.mae.mean(),mae_roi=part.mae_roi.mean(),
               distance_shift=part.primary.mean(),control_shift=part.control.mean(),mono=part.monotone.sum(),
               latent_mono=part.latent_mono.sum(),rho=spearmanr(part.original,part.neutral).statistic))
        u=a[a.roi==roi].pivot(index='t1_id',columns=['arm','dose'])
        bootstrap=np.random.default_rng(c['seed']).integers(len(ids),size=(5000,len(ids)))
        for key in ['reencoded','contrast','entropy','intensity','gap']:
            v=u[key]
            main=v['radial',.5]-v['radial',-.5]
            ctrl=v['tangent',.5]-v['tangent',-.5]
            diff=(main-ctrl).to_numpy()
            low,high=np.quantile(diff[bootstrap].mean(1),[.025,.975])
            test.append(dict(roi=roi,metric=key,n=len(diff),primary=main.mean(),control=ctrl.mean(),
                     delta=diff.mean(),low=low,high=high,p=ttest_1samp(diff,0).pvalue,
                     increasing=int((main>0).sum()),positive=int((diff>0).sum()),
                     neutral_error=(v['radial',0]-v['input',0]).abs().mean()))
    frame=pd.DataFrame(test)
    assert np.isfinite(frame.p).all()
    frame['q']=multipletests(frame.p,method='fdr_bh')[1]
    save(frame,out/'effects.csv')
    save(pd.DataFrame(checks),out/'quality.csv')
    print('FINISHED D3 summaries',len(test))
if __name__=='__main__':main()
