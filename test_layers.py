import unittest
import numpy as np
from layerstudy import ridge,comparison
from layer_inputs import tissue
from benchmark import glcm
from scipy.ndimage import binary_dilation

class LayerTest(unittest.TestCase):
    def test_eval_outcomes_do_not_affect_fit(self):
        r=np.random.default_rng(2)
        x=r.normal(size=(100,18))
        z=np.column_stack([np.ones(100),r.normal(size=(100,2))])
        y=x[:,:4]+z[:,1:2]+r.normal(size=(100,4))*.15
        train=np.arange(100)<60
        val=(np.arange(100)>=60)&(np.arange(100)<80)
        base,a,p=ridge(x,y,z,train,val)
        y[80:]+=123
        base2,b,p2=ridge(x,y,z,train,val)
        np.testing.assert_allclose(a,b)
        np.testing.assert_allclose(p,p2)
        np.testing.assert_allclose(base,base2)
        np.testing.assert_allclose(a,ridge(x*4,y,z,train,val)[1],atol=1e-9)
    def test_gain(self):
        r=np.random.default_rng(5)
        y=r.normal(size=80)
        b=y+r.normal(size=80)
        p=y+r.normal(size=80)*.25
        idx=r.integers(80,size=(500,80))
        q=comparison(y,b,p,idx);s=comparison(y,p,b,idx)
        self.assertAlmostEqual(q['gain'],q['r2']-q['base'])
        self.assertAlmostEqual(q['low'],-s['high'])
        self.assertGreater(q['low'],0)
    def test_cropped_mask(self):
        x=np.random.default_rng(3).normal(size=(16,19,20))
        s=np.full(x.shape,2)
        s[:4,7:11,3:6]=4
        s[2:5,4:9,4:7]=17
        s[8:10,12:14,11:13]=53
        m=np.isin(s,[17,53])
        o=tissue(x,s,[17,53])
        edge=binary_dilation(m,iterations=3)&~m
        self.assertAlmostEqual(o['wm_gap'],x[edge&(s==2)].mean()-x[m].mean())
        self.assertAlmostEqual(o['csf'],(edge&(s==4)).sum()/edge.sum())
        for k,v in glcm(x,m).items():self.assertAlmostEqual(o[k],v)
if __name__=='__main__':unittest.main()
