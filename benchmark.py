"""Fixed co-occurrence descriptors."""
import numpy as np

def glcm(x,roi):
    # Symmetric 3D pooled face neighbors. 32 fixed bins across [-1.5,4.5] whole-image SD.
    lo,hi=np.array(np.where(roi)).min(1),np.array(np.where(roi)).max(1)+1
    box=tuple(slice(a,b) for a,b in zip(lo,hi))
    z=np.clip(np.floor((x[box]+1.5)*32/6),0,31).astype(int)
    m=roi[box]
    h=np.zeros((32,32))
    for a in range(3):
        s=np.moveaxis(m,a,0)
        t=np.moveaxis(z,a,0)
        valid=s[:-1]&s[1:]
        h+=np.bincount(32*t[:-1][valid]+t[1:][valid],minlength=1024).reshape(32,32)
    if h.sum()==0:
        raise ValueError('No within-ROI pairs')
    p=(h+h.T)/(2*h.sum())
    i,j=np.indices(p.shape)
    q=p[p>0]
    return dict(entropy=-(q*np.log2(q)).sum(),contrast=(p*(i-j)**2).sum(),
                autocorrelation=(p*i*j).sum(),cluster_shade=(p*(i+j-2*(p*i).sum())**3).sum())
