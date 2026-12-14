"""Dry run the repeated grid on artificial subjects, without image files."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import pandas as pd
import numpy as np
from common import MTC, REGIONS, LAYERS
from associations import grid
from challenge import incremental, sensitivity
from analysis import GLCM

class GridTest(unittest.TestCase):
    def test_subjects_and_models(self):
        rng=np.random.default_rng(22)
        def sample(start,n,tracer,split):
            d=pd.DataFrame(dict(subject=np.arange(start,start+n),pet_id=np.arange(n),t1_id=np.arange(n),
                age=rng.uniform(55,85,n),gap_days=rng.integers(0,30,n),sex=rng.choice(['M','F'],n),
                G=rng.normal(size=n),icv_mm3=rng.normal(size=n),tracer=tracer,split=split,
                eligible=True,pet_coverage=1.,geom_ok=True,threshold=.1,pairs=10,neff=10,coverage=.9,purity=.3))
            rows=[]
            for roi in REGIONS:
                z=d.assign(roi=roi,volume_mm3=rng.normal(size=n),mean_suvr=rng.normal(size=n),
                           **{k:rng.normal(size=n) for k in GLCM})
                for l in LAYERS:
                    rows.append(z.assign(layer=l,D=rng.normal(size=n),H=rng.normal(size=n),J=rng.normal(size=n)))
            return pd.concat(rows,ignore_index=True)
        ftp=pd.concat([sample(101,140,'FTP','train'),sample(241,30,'FTP','val'),sample(271,50,'FTP','test')],ignore_index=True)
        amy=pd.concat([sample(300,65,'AV45','extension'),sample(365,50,'FBB','extension')],ignore_index=True)
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);c=dict(output=root,seed=7)
            with patch('associations.manifest',return_value=ftp):
                grid(c,ftp,amy)
            r=root/'summary'
            grid_data=pd.read_csv(r/'grid.csv')
            self.assertEqual(len(grid_data),324)
            self.assertEqual(grid_data.q162.count(),162)
            self.assertEqual(grid_data.loc[grid_data.arm.eq('AV45_separate'),'n'].max(),44)
            self.assertEqual(len(pd.read_csv(r/'depth.csv')),324)
            incremental(c,ftp)
            self.assertEqual(len(pd.read_csv(r/'prediction.csv')),216)
            (root/'index').mkdir()
            ftp.to_csv(root/'index/joined.csv',index=False)
            sensitivity(c)
            self.assertEqual(len(pd.read_csv(r/'sensitivity.csv')),6)

if __name__=='__main__':unittest.main()
