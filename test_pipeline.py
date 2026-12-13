"""No participant scans, PET measurements or reference weights needed."""
from tempfile import TemporaryDirectory
from pathlib import Path
import unittest
import numpy as np
import pandas as pd
from common import config,REGIONS,KEY,MTC,save,write_json
from features import distances,metrics,fractions,unit,signature
from analysis import analyze,global_analysis,fit

class Tests(unittest.TestCase):
    def test_positions(self):
        labels=np.zeros((128,128,128),dtype=np.int16)
        labels[8:16,16:24,24:32]=1015
        self.assertEqual(int(fractions(labels)[0,0].argmax()),291)
        both=np.zeros((2,4096))
        both[0,:4]=1
        both[1,8:12]=1
        y=metrics(both,np.tile([0.,1.],2048))
        self.assertEqual((y['H'],y['D'],y['J'],y['pairs']),(.5,.5,1.,6))
        self.assertTrue(y['geom_ok'])
        self.assertTrue(np.isnan(metrics(both*0,np.ones(4096))['D']))

    def test_reference(self):
        x=np.array([[[1.,0.]]])
        y=np.array([[[0.,1.]]])
        d,g=distances(x,x.ravel(),x+y,(x+y).ravel(),(x,x.ravel()))
        self.assertAlmostEqual(float(d[0,0]),1.)
        self.assertAlmostEqual(g,1.)
        d,g=distances(x,x.ravel(),x,x.ravel())
        self.assertAlmostEqual(g,0.)

    def test_statistics(self):
        with TemporaryDirectory() as tmp:
            c=config(Path(__file__).with_name('config.example.json'))
            c['_signature']=['synthetic-test-only']
            c.update(output=Path(tmp),data=Path(tmp),pet_dir=Path(tmp),tau_roi=Path(tmp)/'tau_pet.csv')
            rng=np.random.default_rng(64)
            n=135
            m=pd.DataFrame(dict(subject=['s%d'%i for i in range(n)],pet_id=['I%d'%i for i in range(n)],
                 t1_id=['I%d'%(i+300) for i in range(n)],t1_path='mock',
                 split=['train']*70+['val']*15+['test']*50,visit_order=1,age=rng.normal(70,7,n),
                 sex=rng.choice(['M','F'],n),gap_days=rng.integers(0,31,n),diagnosis=rng.choice(['NC','MCI','AD'],n),
                 tracer='FTP',pet_date='2020-01-01'))
            m['ref_candidate']=(m.split=='train')&(m.diagnosis=='NC')
            save(m,c['data']/'tau_all_visits.csv')
            pet=[]
            fs=[]
            for roi,(l,r) in REGIONS.items():
                x=rng.uniform(.01,.15,n)
                p=m[KEY].assign(tracer='FTP',roi=roi,left_label=l,right_label=r,pet_coverage=1.,
                    pet_status='ok',mean_suvr=1.1+4*x+rng.normal(0,.08,n))
                for f in ['entropy','contrast','autocorrelation','cluster_shade']:
                    p[f]=rng.normal(size=n)
                pet.append(p)
                for level in (3,6,12):
                    for q in (.05,.1,.2):
                        fs.append(m[KEY].assign(roi=roi,geom_ok=True,threshold=q,layer=level,D=x,
                            H=rng.random(n),G=np.linspace(.01,.3,n),icv_mm3=rng.normal(1400000,120000,n),
                            volume_mm3=rng.normal(15000,1000,n)))
            save(pd.concat(pet),c['tau_roi'])
            out=Path(tmp)/'index'
            save(pd.concat(fs),out/'features.csv')
            ref=m[m.ref_candidate]
            write_json(dict(signature=signature(c),manifest=m.t1_id.tolist(),reference=dict(zip(ref.subject,ref.t1_id))),
                       out/'features.json')
            analyze(c,'index')
            p=pd.read_csv(out/'primary.csv')
            self.assertTrue(p.status.eq('ok').all(),p.status.tolist())
            self.assertGreater(p.beta.iloc[0],0)
            self.assertEqual(len(pd.read_csv(out/'exploratory36.csv')),36)
            self.assertEqual(len(pd.read_csv(out/'nested_models.csv')),4)
            self.assertTrue((out/'test_scatter.png').is_file())
            m.rename(columns={'subject':'Subject','pet_id':'PET ID','t1_id':'T1 ID'}).assign(
                META_TEMPORAL_SUVR=rng.normal(size=n)).to_excel(c['pet_dir']/'tau.xlsx',index=False)
            global_analysis(c,'index')
            self.assertEqual(pd.read_csv(out/'global.csv').status.iloc[0],'ok')
            # Repeated subject random intercept.
            long=pd.concat([m,m],ignore_index=True)
            long['z']=rng.normal(size=2*n)
            long['mean_suvr']=long.z+np.tile(rng.normal(size=n),2)+rng.normal(size=2*n)
            self.assertEqual(fit(long,group='subject')['status'],'ok')

if __name__=='__main__':
    unittest.main()
