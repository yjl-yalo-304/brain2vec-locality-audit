"""No real data, GPU or pretrained assets needed."""
import unittest
import numpy as np
import pandas as pd
import statsmodels.formula.api as sm
import torch
from encoder import restore
from features import metrics,distances
from associations import ols, inference, bhtab
from benchmark import glcm

class Audit(unittest.TestCase):
    def test_HC3(self):
        rng=np.random.default_rng(32)
        n=195
        x=pd.DataFrame(dict(age=rng.normal(size=n),sex=rng.choice(['F','M'],n),gap_days=rng.integers(0,31,n),
                       D=rng.normal(size=n),H=rng.normal(size=n),mean_suvr=rng.normal(size=n)))
        a,u=ols(x,'D',x,('H',))
        z=x.assign(z=(x.D-x.D.mean())/x.D.std())
        m=sm.ols('mean_suvr~z+age+C(sex)+gap_days+H',z).fit(cov_type='HC3',use_t=True)
        np.testing.assert_allclose([a['beta'],a['p'],a['se']],[m.params.z,m.pvalues.z,m.bse.z])
        b,v=ols(x,'H',x,('D',))
        g=x.assign(mix=z.z-(x.H-x.H.mean())/x.H.std(),total=z.z+(x.H-x.H.mean())/x.H.std())
        m=sm.ols('mean_suvr~mix+total+age+C(sex)+gap_days',g).fit(cov_type='HC3',use_t=True)
        r=inference(a['beta']-b['beta'],u-v,6)
        np.testing.assert_allclose([r['beta'],r['se']],[2*m.params.mix,2*m.bse.mix])

    def test_grid(self):
        a=np.zeros((2,4096))
        a[0,:4]=.3
        a[1,4:8]=.3
        x=np.zeros(4096)
        x[:8:2]=1
        r=metrics(a,x)
        self.assertEqual(r['pairs'],6)
        self.assertAlmostEqual(r['J'],1)
        self.assertAlmostEqual(r['D'],.5)
        self.assertAlmostEqual(r['H'],.5)
        x[:8]=[0,0,0,0,1,1,1,1]
        b=metrics(a,x)
        self.assertAlmostEqual(b['H'],.5)
        self.assertAlmostEqual(b['J'],0)

    def test_no_self(self):
        x=np.array([[[1.,0.]]]);y=x[...,::-1]
        d,g=distances(x,x.flatten(),x+y,(x+y).flatten(),(x,x.flatten()))
        self.assertAlmostEqual(float(d[0,0]),1.)
        self.assertAlmostEqual(g,1.)

    def test_permutation(self):
        torch.manual_seed(5)
        idx=torch.randperm(4096)
        x=torch.zeros((1,4097,768))
        x[:,1:,0]=idx
        u=restore(x,idx.argsort()[None])
        self.assertTrue(torch.equal(u[0,:,0],torch.arange(4096)))

    def test_glcm(self):
        a=np.zeros((2,2,2));a[0]=6/32
        self.assertAlmostEqual(glcm(a,np.ones_like(a,dtype=bool))['contrast'],1/3)

    def test_families(self):
        d=bhtab([dict(g=i,p=v) for i in [1,2] for v in [.01,.2,.5]],['g'])
        self.assertAlmostEqual(d.q.min(),.03)
if __name__=='__main__':unittest.main()
