"""Fast algebra and statistical tests on artificial arrays only."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from crossed import cross
from benchmark import glcm,predict
from analysis import GLCM

class AuditTests(unittest.TestCase):
    def test_storage_change(self):
        import nibabel as nib
        from imaging import match_storage,transform_labels
        ref=nib.Nifti1Image(np.zeros((3,5,7),np.float32),np.diag([-1,-1,1,1]))
        for diag in [[1,1,1],[1,-1,1],[-1,-1,1]]:
            a=nib.Nifti1Image(np.arange(105,dtype='int16').reshape(3,5,7),np.diag(diag+[1]))
            oriented,change=match_storage(a,ref)
            np.testing.assert_array_equal(transform_labels(a,a,oriented,change),oriented.get_fdata())
            self.assertGreater(np.linalg.det(change),0)

    def test_visible_once(self):
        from masked import masks
        v=~masks(17)
        self.assertTrue(v.sum(0).eq(1).all() and v.sum(1).eq(1024).all())

    def test_gain_cancellation(self):
        self.assertAlmostEqual(cross(4,1,1,4),2)
        self.assertAlmostEqual(cross(4*3*5,3*7,2*5,4*2*7),2)
        self.assertAlmostEqual(cross(2,4,3,6),0)
        with self.assertRaises(ValueError):
            cross(1,0,0,1)

    def test_face_counts(self):
        a=np.zeros((2,2,2))
        a[0]=6/32
        p=glcm(a,np.ones_like(a,dtype=bool))
        self.assertAlmostEqual(p['contrast'],1/3)
        self.assertAlmostEqual(p['cluster_shade'],0)
        self.assertAlmostEqual(glcm(a,a==0)['entropy'],0)

    def test_paired_bootstrap(self):
        rng=np.random.default_rng(3)
        n=180
        cols=['age','gap_days','volume_mm3','icv_mm3','D','G','sf','D3','D12','H','residual','purity',*GLCM]
        x=pd.DataFrame(rng.standard_normal((n,len(cols))),columns=cols)
        x['subject']=np.arange(n)
        x['split']=['train']*100+['val']*40+['test']*40
        x['sex_bin']=np.arange(n)%2
        x['sex']=x.sex_bin.astype(str)
        x['mean_suvr']=x.D+.02*rng.standard_normal(n)
        with tempfile.TemporaryDirectory() as d:
            predict(x,Path(d),12)
            p=pd.read_csv(Path(d)/'prediction.csv')
            self.assertEqual(len(p),30)
            a=p[p.model=='plus_D6']
            self.assertTrue((a.r2>.98).all() and (a.low>0).all())

if __name__=='__main__':
    unittest.main()
