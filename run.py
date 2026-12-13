"""Run from model/ or point --config at another JSON file."""
import argparse
import shutil
import sys
from pathlib import Path
sys.dont_write_bytecode=True
import pandas as pd
from common import BASE,KEY,config,inputs,manifest,read_pet,save,verify,write_json

def audit(c):
    verify(c)
    all_t=manifest(c,'all')
    p=read_pet(c)
    ix=manifest(c,'index')
    pilot=manifest(c,'pilot')
    tr=manifest(c,'train')
    if len(pilot.merge(tr,on=['subject','t1_id','t1_path'],validate='one_to_one'))!=len(pilot):
        raise ValueError('Pilot not a subset of training index visits')
    merged=all_t.merge(p,on=KEY+['tracer'],validate='one_to_many')
    if len(merged)!=6*len(all_t):
        raise ValueError('Incomplete Tau PET table')
    mtc=merged[(merged.visit_order==1)&(merged.roi=='MTC_middletemporal')&(merged.pet_coverage>=.95)]
    result=dict(tau_subjects=len(ix),tau_pairs=len(all_t),tau_roi_rows=len(merged),
                splits=ix.split.value_counts().to_dict(),nc_candidates=int(tr.ref_candidate.sum()),
                mtc95=mtc.split.value_counts().to_dict(),pilot=len(pilot),
                weights_sha256=c['weight_sha256'],template_sha256=c['template_sha256'],
                flirt_found=bool(shutil.which(c['flirt'])))
    if (c['pet_dir']/c.get('abeta_manifest', 'amyloid.xlsx')).exists():
        a=manifest(c,'abeta')
        result.update(abeta=len(a),overlap=len(set(a.subject)&set(all_t.subject)),
                      abeta_roi_found=c['abeta_roi'].is_file())
    print(result)
    write_json(result,c['output']/'audit.json')

def paths(c,cohort,d,tag):
    rows=[]
    for r in d.itertuples():
        native,seg=inputs(c,r,cohort)
        rows.append(dict(t1_id=r.t1_id,brain=str(native),seg=str(seg),brain_ok=native.is_file(),
                         seg_ok=seg.is_file(),icv_ok=native.with_name('T1_brain_mask_native.nii.gz').is_file()))
    df=pd.DataFrame(rows)
    save(df,c['output']/cohort/f'paths{tag}.csv')
    print(df[['brain_ok','seg_ok','icv_ok']].sum(),'\nExpected',len(df),'per column')
    if not df.brain_ok.all() or not df.seg_ok.all():
        raise FileNotFoundError(f'Check {cohort}/paths{tag}.csv and config.json')
    if not shutil.which(c['flirt']):
        raise FileNotFoundError('FSL flirt not on PATH')

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action',choices=['audit','preflight','smoke','extract','review','perturb','score','analyze','global','explain','latent'])
    ap.add_argument('--config',type=Path,default=BASE/'config.json')
    ap.add_argument('--cohort',choices=['pilot','train','val','test','index','all','abeta'],default='pilot')
    ap.add_argument('--limit',type=int,help='First N for preflight/extract/perturb, or validation cases in latent')
    ap.add_argument('--redo',action='store_true',help='Replace selected extraction caches')
    ap.add_argument('--device',help='cpu, cuda or cuda:0')
    a=ap.parse_args()
    if a.limit is not None and (a.limit<1 or a.action not in ['preflight','extract','perturb','latent']):
        ap.error('Invalid --limit')
    c=config(a.config)
    if a.device:
        c['device']=a.device
    k,op=a.cohort,a.action
    if op=='audit':
        return audit(c)
    if op in ('review','explain'):
        from review import pilot_report,explain
        return pilot_report(c) if op=='review' else explain(c)
    if op=='smoke':
        from encoder import smoke
        return smoke(c)
    if op=='latent':
        from encoder import load
        from experiments import latent
        return latent(c,load(c),a.limit or 3)
    if op in ['preflight','extract','perturb']:
        if op=='perturb' and k!='pilot':
            ap.error('perturb runs only on pilot')
        d=manifest(c,k)
        if a.limit:
            d=d.head(a.limit)
        if d.empty:
            ap.error('Empty input')
        tag=f'_first{a.limit}' if a.limit else ''
        if op!='perturb':
            verify(c)
            paths(c,k,d,tag)
        if op=='preflight':
            return
        from encoder import load
        model=load(c)
        if op=='perturb':
            from experiments import perturb
            return perturb(c,model,d)
        from imaging import batch
        return batch(c,k,d,model,a.redo,tag)
    if op=='score':
        from features import score
        return score(c,k)
    if op in ['analyze','global']:
        from analysis import analyze,global_analysis
        if k not in ('train','index','all','abeta'):
            ap.error('Specify --cohort train, index, all or abeta for analysis')
        if op=='global':
            return global_analysis(c,k)
        return analyze(c,k)

if __name__=='__main__':
    main()
