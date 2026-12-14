import unittest
import torch
import torch.nn.functional as F
import numpy as np
from d3edit import rotate,PARITY
from d3report import paste

class TestD3(unittest.TestCase):
    def test_angle_and_control(self):
        torch.manual_seed(9)
        v=torch.randn(16,768); ref=F.normalize(v+.2*torch.randn_like(v),dim=-1)
        y,d=rotate(v,ref,42)
        angle=torch.acos((F.normalize(v.double(),dim=-1)*F.normalize(ref.double(),dim=-1)).sum(-1))
        for j,f in enumerate([.5,.75,1,1.25,1.5]):
            torch.testing.assert_close(d[j],1-torch.cos(angle*f),rtol=1e-5,atol=1e-7)
        for j,k in [(0,5),(4,6)]:
            torch.testing.assert_close((y[j]-v).norm(dim=1),(y[k]-v).norm(dim=1))
        torch.testing.assert_close(d[5],d[6],rtol=1e-5,atol=1e-7)
        self.assertTrue(torch.allclose(y[2],v))
    def test_complementary_paste(self):
        rng=np.random.default_rng(34)
        x=rng.normal(size=(128,128,128)).astype(np.float32)
        ordered=torch.tensor(x).reshape(16,8,16,8,16,8).permute(0,2,4,1,3,5).reshape(4096,512).numpy()
        y=np.zeros_like(x)
        for k in (0,1):
            ids=np.flatnonzero(PARITY==k)
            y=paste(y,ids,ordered[ids])
        np.testing.assert_array_equal(x,y)
        m=PARITY.reshape(16,16,16)
        for axis in range(3):self.assertTrue((abs(np.diff(m,axis=axis))==1).all())
if __name__=='__main__':unittest.main()
