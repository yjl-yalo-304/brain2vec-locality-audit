"""Post hoc seam sensitivity for the GLCM contrast endpoint. Uses existing private reconstructions."""
import numpy as np
import pandas as pd
from common import config,manifest,folder,REGIONS,save
from d3report import paste,scan,TARGETS,glcm

def edges(m):
    p=np.ravel_multi_index(np.where(m),m.shape)
    grid=np.arange(m.size,dtype=np.int32).reshape(m.shape)
    groups=[[],[]]
    for axis in range(3):
        ids=np.moveaxis(grid,axis,0)
        a=np.moveaxis(m,axis,0)
        i,j,k=np.where(a[:-1]&a[1:])
        for kind in [0,1]:
            w=((i%8)==7)==kind
            groups[kind].append(np.stack([ids[i[w],j[w],k[w]],ids[i[w]+1,j[w],k[w]]]))
    return [np.concatenate(g,axis=1) for g in groups]

def split(x,ix):
    def quantize(idx):
        return np.clip(np.floor((x.ravel()[idx]+1.5)*32/6),0,31).astype(int)
    return np.array([np.mean((quantize(a)-quantize(b))**2) for a,b in ix])

def main():
    c=config();root=c['output']/'d3edit'
    rows=[]
    for roi in TARGETS:
        for t in manifest(c,'val').t1_id:
            x,s,_=scan(folder(c,'val',t))
            m=np.isin(s,REGIONS[roi]);ix=edges(m)
            n=np.array([len(i[0]) for i in ix])
            assert min(n)>0
            vals=[]
            with np.load(root/roi/(t+'.npz')) as z:
                pred=z['pred']
                for j in [0,4,5,6,2]:
                    y=paste(x,z['idx'],pred[j])
                    v=split(y,ix)
                    np.testing.assert_allclose(n@v/n.sum(),glcm(y,m)['contrast'],atol=1.e-8)
                    vals.append(v)
            for k,part in enumerate(['within','across']):
                rows.append(dict(roi=roi,part=part,t1_id=t,fraction=n[k]/n.sum(),
                    main=vals[1][k]-vals[0][k],control=vals[3][k]-vals[2][k],zero=vals[4][k]))
    a=pd.DataFrame(rows);a['effect']=a.main-a.control
    a['weighted']=a.effect*a.fraction
    save(a,root/'private_edges.csv')
    total=[]
    for (r,k),v in a.groupby(['roi','part']):
        assert v.t1_id.nunique()==len(v)==65
        rng=np.random.default_rng(c['seed'])
        lo,hi=np.quantile(rng.choice(v.effect.to_numpy(),(5000,len(v))).mean(1),[.025,.975])
        total.append(dict(roi=r,part=k,n=len(v),**v.mean(numeric_only=True).to_dict(),
                   positive=(v.effect>0).sum(),low=lo,high=hi))
    save(pd.DataFrame(total),root/'group/edges.csv')
    print('FINISHED seam check',len(total),flush=True)
if __name__=='__main__':main()
