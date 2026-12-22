"""Public DA-GSCE entry. Default/help/print-command never load models or data."""
import argparse,json,os,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
PROJECTS=ROOT/'projects'
LOCAL=PROJECTS/'DA_GSCE_MOSI_LocalRefine_20261219'
DATASETS=('CH_SIMS','CH_SIMSV2','MOSI')
def absolute(value):
    return str(Path(value).expanduser().resolve()) if value is not None else None
def call(script,args,python=None,print_only=False):
    script=Path(script)
    if not script.is_file():raise FileNotFoundError('Missing source entry: '+str(script))
    cmd=[python or sys.executable,'-B',str(script)]+list(args)
    if print_only:
        print(json.dumps({'command':cmd,'working_directory':str(script.parent),'executed':False},indent=2))
        return 0
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1',PYTHONIOENCODING='utf-8')
    return subprocess.call(cmd,cwd=str(script.parent),env=env)
def inventory():
    return {'model':'DA-GSCE','head':'T/A/V/GA/GV: 5 x 64 -> 320 -> Linear77/ReLU/Dropout/Linear1 -> native_scale*tanh',
      'datasets':{'CH_SIMS':{'TRAIN':1368,'VALID':456,'final_BERT_trainable':'last4'},
                  'CH_SIMSV2':{'TRAIN':2722,'VALID':647,'final_BERT_trainable':'last4'},
                  'MOSI':{'TRAIN':1284,'VALID':229,'final_BERT_trainable':'last12','matched_control':'last4'}},
      'training':{'seeds':[2026,2027,2028],'loss':'native L1','max_epochs':32,'patience':6,'microbatch':4,'accumulation':8,'selection':'complete VALID MAE, improvement > 1e-6'},
      'assets_included':False,'weights_included':False,
      'diagnosis':'EGR/CCV on fixed formed evidence; historical MOSI R4 certificates do not certify the R12 predictor',
      'execution':'inventory only; no model/data loading'}
def train_command(a):
    output=absolute(a.output)
    if a.dataset!='MOSI' or a.profile=='reference-r4':
        if a.dataset!='MOSI' and a.profile!='final':raise ValueError('Chinese profiles use --profile final')
        missing=[x for x in ('data','bert','descriptions')if not getattr(a,x)]
        if missing:raise ValueError('Reference training requires '+', '.join('--'+x for x in missing))
        script=PROJECTS/'DA_GSCE_CompleteModel_20261210/code/train_complete.py'
        args=['--dataset',a.dataset,'--arm','plain_concat','--head-width','128',
              '--data',absolute(a.data),'--bert',absolute(a.bert),'--descriptions',absolute(a.descriptions),
              '--cache',absolute(a.cache or ROOT/'work/cache'),'--output',output,'--seed',str(a.seed),'--device',a.device,
              '--epochs','32','--patience','6','--batch-size','4','--eval-batch-size','4','--accumulation','8',
              '--lr','0.0005','--bert-lr','0.00002','--weight-decay','0.0001']
    else:
        if not a.resources:raise ValueError('MOSI requires --resources; first run prepare-mosi-resources')
        last12=a.profile=='final';stage='stage4'if last12 else'stage1';preset='last12_blocks'if last12 else'lower_head'
        script=LOCAL/stage/'package/code/train_targeted.py'
        if a.plan:plan=Path(absolute(a.plan))
        elif a.seed==2026:plan=LOCAL/stage/'package/configs'/('LOCAL_LAST12_PLAN.json'if last12 else'LOCAL_TRAINING_PLAN.json')
        else:plan=LOCAL/'replication/plans'/(preset+'_seed'+str(a.seed)+'.json')
        if not plan.is_file():raise FileNotFoundError('Missing declared training plan: '+str(plan))
        args=['--dataset','MOSI','--arm','all_sources','--preset',preset,'--plan',str(plan),
              '--resources',absolute(a.resources),'--seed',str(a.seed),'--job-id',preset+'_seed'+str(a.seed),
              '--output',output,'--device',a.device]
    if a.smoke:args.append('--smoke')
    return script,args
def main():
    p=argparse.ArgumentParser(description=__doc__)
    sp=p.add_subparsers(dest='command')
    sp.add_parser('inventory',help='show public model profiles; no model/data access')
    v=sp.add_parser('verify',help='source syntax and release-file checks, no model imports')
    v.add_argument('--manifest',help='optional relative-file -> SHA256 JSON')
    t=sp.add_parser('train',help='explicit TRAIN/VALID run; local data and correct environment required')
    t.add_argument('--dataset',choices=DATASETS,required=True)
    t.add_argument('--profile',choices=['final','matched-r4','reference-r4'],default='final')
    t.add_argument('--seed',type=int,choices=[2026,2027,2028],default=2026)
    t.add_argument('--output',required=True);t.add_argument('--data');t.add_argument('--bert')
    t.add_argument('--descriptions');t.add_argument('--cache');t.add_argument('--resources');t.add_argument('--plan')
    t.add_argument('--device',default='cuda:0');t.add_argument('--python');t.add_argument('--smoke',action='store_true')
    t.add_argument('--print-command',action='store_true')
    m=sp.add_parser('prepare-mosi-resources',help='build/verify local TRAIN/VALID memmaps and pinned BERT, no model forward')
    m.add_argument('--cache',help='existing complete MOSI cache; alternatively supply data/descriptions/cache-root')
    m.add_argument('--data');m.add_argument('--descriptions');m.add_argument('--cache-root')
    m.add_argument('--bert',required=True);m.add_argument('--output',required=True);m.add_argument('--python')
    m.add_argument('--print-command',action='store_true')
    s=sp.add_parser('score-csv',help='score a user-supplied id,y,prediction CSV; stdlib only')
    s.add_argument('--dataset',choices=DATASETS,required=True);s.add_argument('--csv',required=True);s.add_argument('--output')
    d=sp.add_parser('diagnose-trace',help='S/K/D for one supplied frozen trace; not a native-head rerun')
    d.add_argument('--dataset',choices=DATASETS,required=True);d.add_argument('--trace',required=True)
    d.add_argument('--output',required=True);d.add_argument('--epsilon',type=float,default=.05)
    d.add_argument('--guard',type=float,default=2e-5);d.add_argument('--readout-budget',type=int,default=512)
    d.add_argument('--bound-budget',type=int,default=4096)
    e=sp.add_parser('explain-reference',help='advanced historical native-head replay; requires intact external archived deployment')
    e.add_argument('--evidence-root',required=True);e.add_argument('--final-root',required=True)
    e.add_argument('--final-results',required=True);e.add_argument('--output',required=True)
    e.add_argument('--gpus',nargs='+',default=['0']);e.add_argument('--python');e.add_argument('--print-command',action='store_true')
    a=p.parse_args()
    if a.command in (None,'inventory'):
        print(json.dumps(inventory(),indent=2));return 0
    if a.command=='verify':
        return call(ROOT/'tools/verify_source.py',['--root',str(ROOT)]+(['--manifest',absolute(a.manifest)]if a.manifest else[]))
    if a.command=='train':
        script,args=train_command(a);return call(script,args,a.python,a.print_command)
    if a.command=='prepare-mosi-resources':
        args=['--bert',absolute(a.bert),'--output',absolute(a.output)]
        for key in ('cache','data','descriptions','cache_root'):
            val=getattr(a,key)
            if val:args+=['--'+key.replace('_','-'),absolute(val)]
        return call(ROOT/'tools/prepare_mosi_resources.py',args,a.python,a.print_command)
    if a.command=='score-csv':
        args=['--dataset',a.dataset,'--csv',absolute(a.csv)]
        if a.output:args+=['--output',absolute(a.output)]
        return call(ROOT/'tools/score_csv.py',args)
    if a.command=='diagnose-trace':
        return call(ROOT/'tools/diagnose_trace.py',['--dataset',a.dataset,'--trace',absolute(a.trace),'--output',absolute(a.output),
                    '--epsilon',str(a.epsilon),'--guard',str(a.guard),'--readout-budget',str(a.readout_budget),'--bound-budget',str(a.bound_budget)])
    if a.command=='explain-reference':
        src=Path(absolute(a.evidence_root))
        if not (src/'configs/FROZEN_EVIDENCE_TASKS.json').is_file():raise FileNotFoundError('External archived evidence registration required; private registrations are not shipped')
        return call(src/'code/run_evidence.py',['run','--final-root',absolute(a.final_root),'--result-root',absolute(a.final_results),
                    '--output',absolute(a.output),'--gpus']+a.gpus,a.python,a.print_command)
    return 2
if __name__=='__main__':
    try:raise SystemExit(main())
    except (ValueError,FileNotFoundError)as exc:
        print('ERROR: '+str(exc),file=sys.stderr);raise SystemExit(2)
