"""Collect all predeclared arms, keeping partial runs visibly partial."""
import argparse,csv,hashlib,json,tarfile
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
ARMS=('frozen_global','tuned_global','tuned_attention')
def read_csv(p):
    with open(p,encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def write_csv(p,rows):
    with open(p,'w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main(a):
    out=ROOT/'outputs';runs=Path(a.runs_dir).resolve() if a.runs_dir else out/'development';results={};rows=[];missing=[];errors=[]
    for arm in ARMS:
        folder=runs/arm/('seed_'+str(a.seed));p=folder/'complete.json'
        if not p.is_file(): missing.append(arm);continue
        r=json.loads(p.read_text(encoding='utf8'))
        if r.get('status')!='completed' or r['VALID']['N']!=647: errors.append(arm+': incomplete population');continue
        checkpoint=folder/'best.pt'
        if not checkpoint.is_file():errors.append(arm+': matching checkpoint missing');continue
        h=hashlib.sha256()
        with open(checkpoint,'rb') as f:
            for block in iter(lambda:f.read(1<<20),b''):h.update(block)
        if h.hexdigest()!=r.get('checkpoint_SHA256'):errors.append(arm+': checkpoint SHA changed');continue
        prediction_path=folder/'valid_predictions.csv'
        if not prediction_path.is_file():errors.append(arm+': missing per-example predictions');continue
        predictions=read_csv(prediction_path)
        if len(predictions)!=647 or len({x['id'] for x in predictions})!=647:errors.append(arm+': wrong or duplicated prediction population');continue
        yy=np.asarray([float(x['y']) for x in predictions],dtype=np.float64)
        pp=np.asarray([float(x['prediction']) for x in predictions],dtype=np.float64)
        if not np.isfinite(yy).all() or not np.isfinite(pp).all():errors.append(arm+': nonfinite CSV values');continue
        mae=float(abs(yy-pp).mean());corr=float(np.corrcoef(yy,pp)[0,1]) if np.std(pp)>0 else None
        if abs(mae-r['VALID']['MAE'])>1e-10 or (corr is None)!=(r['VALID']['Corr'] is None) or corr is not None and abs(corr-r['VALID']['Corr'])>1e-10:
            errors.append(arm+': CSV independently recomputed metrics differ');continue
        results[arm]=r
        rows.append({'arm':arm,'N':r['VALID']['N'],'MAE':r['VALID']['MAE'],'Corr':r['VALID']['Corr'],
                     'Acc3':r['VALID']['Acc3'],'parameters_registered':r['parameters']['registered'],
                     'parameters_trainable':r['parameters']['trainable'],'selected_epoch':r['selected_epoch'],
                     'training_wall_seconds':r['seconds']})
    if results and len({r['initial_state_SHA256'] for r in results.values()})!=1: errors.append('paired initial state SHA differs')
    if rows: write_csv(out/'VALID_COMPARISON.csv',rows)
    pairs=[]
    for reference,candidate in [('frozen_global','tuned_global'),('tuned_global','tuned_attention')]:
        if reference not in results or candidate not in results:continue
        arows=read_csv(runs/reference/('seed_'+str(a.seed))/'valid_predictions.csv')
        brows=read_csv(runs/candidate/('seed_'+str(a.seed))/'valid_predictions.csv')
        if [r['id'] for r in arows]!=[r['id'] for r in brows]:errors.append('ID order mismatch '+candidate);continue
        for x,y in zip(arows,brows):
            if float(x['y'])!=float(y['y']):raise ValueError('Target mismatch')
            pairs.append({'comparison':candidate+' minus '+reference,'id':x['id'],'y':float(x['y']),
                          'reference_prediction':float(x['prediction']),'candidate_prediction':float(y['prediction']),
                          'paired_absolute_error_delta':float(y['absolute_error'])-float(x['absolute_error'])})
    if pairs:write_csv(out/'PAIRED_VALID.csv',pairs)
    status={'status':'completed' if not missing and not errors else 'partial_or_failed',
            'missing_arms':missing,'errors':errors,'seed':a.seed,'TEST_used':False,'runs_directory':str(runs),
            'scope':'exploratory official VALID; no selection or promotion using TEST',
            'comparison':rows,
            'new_model_promoted':False,'promotion_requires':'inspect matched VALID effects, mechanisms and subsequent independent verification'}
    (out/'FINAL_STATUS.json').write_text(json.dumps(status,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    target=out/'DA_GSCE_ChineseFrontend_review.tar.gz'
    with tarfile.open(target,'w:gz') as t:
        for d in ('code','scripts','configs','QA','vendor'):
            for p in (ROOT/d).rglob('*'):
                if p.is_file() and '__pycache__' not in p.parts:t.add(p,arcname=str(p.relative_to(ROOT)))
        for p in out.rglob('*'):
            if not p.is_file() or p==target or p.suffix=='.tmp':continue
            if p.suffix=='.pt' and not a.include_checkpoints:continue
            if p.suffix in ('.json','.jsonl','.csv','.log','.txt') or a.include_checkpoints and p.suffix=='.pt':t.add(p,arcname=str(p.relative_to(ROOT)))
    print(json.dumps({'archive':str(target),'status':status['status'],'bytes':target.stat().st_size},ensure_ascii=False),flush=True)
    if errors or missing: raise RuntimeError('; '.join(errors+['missing arm: '+x for x in missing]))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=2026);p.add_argument('--include-checkpoints',action='store_true');p.add_argument('--runs-dir');main(p.parse_args())