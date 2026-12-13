"""T1-only geometric QC and interpretation. No PET outcomes."""
import numpy as np
import pandas as pd
from scipy.ndimage import binary_dilation
import nibabel as nib
from common import MTC,REGIONS,KEY,folder,save,manifest
from experiments import scan

def pilot_report(c):
    out=c['output']/'pilot'
    d=pd.read_csv(out/'geometry.csv')
    data=manifest(c,'pilot')
    if (set(d.t1_id)!=set(data.t1_id) or d.duplicated(['roi','t1_id']).any()
        or len(d)!=len(REGIONS)*len(data)):
        raise ValueError('Re-run extract for the whole pilot')
    summary=d.groupby('roi').agg(n=('geom_ok','size'),passed=('geom_ok','sum'),
              median_neff=('neff','median'),median_purity=('purity','median'),
              median_coverage=('coverage','median'),both=('bilateral','sum'))
    save(summary.reset_index(),out/'geometry_summary.csv')
    print(summary.to_string())
    rows=['<!doctype html><html lang="zh"><meta charset="UTF-8"><title>Brain2Vec T1 质控</title>',
          '<style>body{background:#fafafa;color:#153344;font:16px sans-serif;max-width:1100px;margin:35px auto}',
          'td,th{padding:6px 12px}img{width:100%}table{border-collapse:collapse}h3{margin-top:32px}</style>',
          '<h1>30 人预实验 · T1 空间质控</h1>',summary.round(3).to_html(),
          '<p>橙色表示颞中回，蓝线表示 8³ 图像块边界。每轴选取标签最多的切面，非放射学标准显示。</p>']
    n=summary.loc[MTC,'passed']
    rows.append(f'<p>颞中回通过 {n}/{len(data)}。拟议最低比例 80%。另需人工检查左右、错位和邻区混入。</p>')
    for r in d[d.roi==MTC].sort_values(['geom_ok','purity']).itertuples():
        rows.append(f'<h3>{r.t1_id}　{"通过" if r.geom_ok else "待查"}　覆盖 {r.coverage:.1%}　纯度 {r.purity:.1%}　有效块数 {r.neff:.1f}</h3>')
        rows.append(f'<img loading="lazy" src="../tau/cache/{r.t1_id}/grid.png" alt="T1 + MTC">')
    (out/'review.html').write_text('\n'.join(rows)+'</html>',encoding='utf-8')

def explain(c):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    out=c['output']/'train'
    from analysis import feature_table
    data,f=feature_table(c,'train')
    sel=f[(f.roi==MTC)&(f.layer==6)&(f.threshold==.1)&f.geom_ok]
    s=data.merge(sel,on=KEY,validate='one_to_one').sort_values('D')
    if len(s)<10:
        raise ValueError('Need at least ten eligible training cases')
    if c['site_table']:
        s=s.merge(pd.read_csv(c['site_table'],dtype={'site':str}),on='t1_id',validate='one_to_one')
    rows=[]
    for r in s.itertuples():
        x,seg,aff=scan(folder(c,'train',r.t1_id))
        roi=np.isin(seg,REGIONS[MTC])
        border=binary_dilation(roi,iterations=3)&~roi
        wm=border & np.isin(seg,[2,41])
        csf=border & np.isin(seg,[4,5,14,15,24,43,44])
        rows.append(dict(t1_id=r.t1_id,D=r.D,volume_mm3=r.volume_mm3,purity=r.purity,
            gray_white_z=float(x[wm].mean()-x[roi].mean()) if wm.sum()>10 else np.nan,
            border_csf_fraction=csf.sum()/max(1,border.sum())))
    descriptors=pd.DataFrame(rows)
    save(descriptors,out/'anatomy.csv')
    save(descriptors.drop(columns='t1_id').corr(method='spearman').reset_index(),out/'anatomy_spearman.csv')
    # Match opposite extremes by sex, age, volume and (when supplied) site.
    n=len(s)//4
    candidates=[]
    for a in s.iloc[:n].itertuples():
        for b in s.iloc[-n:].itertuples():
            if a.sex!=b.sex or getattr(a,'site',None)!=getattr(b,'site',None):
                continue
            cost=abs(a.age-b.age)/max(1,s.age.std())+abs(a.volume_mm3-b.volume_mm3)/max(1,s.volume_mm3.std())
            candidates.append((cost,a.t1_id,b.t1_id))
    used=set()
    pairs=[]
    for cost,a,b in sorted(candidates):
        if a not in used and b not in used and cost<=2.5:
            used.update([a,b])
            pairs.append((a,b,cost))
        if len(pairs)>=4:
            break
    if not pairs:
        raise ValueError('No matched extremes')
    save(pd.DataFrame(pairs,columns=['low','high','cost']),out/'examples.csv')
    fig,axes=plt.subplots(len(pairs),4,figsize=(12,3*len(pairs)),squeeze=False)
    for i,(a,b,_) in enumerate(pairs):
        scans=[]
        for t in [a,b]:
            x,seg,aff=scan(folder(c,'train',t))
            roi=np.isin(seg,REGIONS[MTC])
            score=np.load(out/'maps'/(t+'.npy'))[1]
            # Patch centers in input voxels are 3.5,11.5,...,123.5.
            grid=np.diag([8.,8.,8.,1.])
            grid[:3,3]=3.5
            nib.save(nib.Nifti1Image(score,aff@grid),out/'maps'/(t+'_layer6.nii.gz'))
            scans.append((x,roi,score))
        z=(scans[0][1].sum((0,1))+scans[1][1].sum((0,1))).argmax()
        mx=max(float(s[2][:,:,z//8].max()) for s in scans)
        for j,(x,roi,score) in enumerate(scans):
            for k in (0,1):
                ax=axes[i,2*j+k]
                ax.imshow(np.rot90(x[:,:,z]),cmap='gray',vmin=-1.5,vmax=3.)
                if k:
                    ax.imshow(np.rot90(score[:,:,z//8]),interpolation='nearest',extent=(-.5,127.5,127.5,-.5),
                              alpha=.55,cmap='inferno',vmin=0,vmax=mx)
                ax.contour(np.rot90(roi[:,:,z]),levels=[.5],colors=['cyan'],linewidths=.6)
                ax.set_title(('Low D' if j==0 else 'High D')+(' | block distance' if k else ' | T1'))
                ax.axis('off')
    fig.tight_layout()
    fig.savefig(out/'examples.png',dpi=160)
    plt.close(fig)
