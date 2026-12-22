"""One fixed inference/diagnosis batch on eighteen existing receivers; no trainer."""
import argparse,json,os,shutil,signal,subprocess,sys,time
from pathlib import Path
from workflow_support_v2 import read,write,sha,event,active_processes,acquire_lock,release_lock
ROOT=Path(__file__).resolve().parents[1]

def preflight(a,out):
    import training_registry_v2 as registry
    config=read(a.config);mf=ROOT/'outputs/matrix/all_RESULTS.json'
    if sha(mf)!=config['accepted_matrix_SHA256']:raise RuntimeError('Accepted training matrix changed; nothing trained')
    matrix=read(mf)
    if matrix.get('status')!='completed' or matrix.get('result_count')!=126 or matrix.get('failures') or matrix.get('blocked_datasets'):raise RuntimeError('Require completed original 126-run matrix')
    event('preflight_started',existing_training_runs=126,action='checkpoint_SHA_and_VALID_CSV_verification',new_training=0)
    records,issues,stages=registry.load_matrix((ROOT/'outputs').resolve())
    formal=[r for r in records if not r['qa']]
    if issues or len(formal)!=126 or any(not r['row']['checkpoint_file_rehashed'] for r in formal):raise RuntimeError('Original training verification failed: '+json.dumps(issues))
    source={r['task']['dataset']+'__'+r['task']['arm']+'__'+str(r['task']['seed']):r for r in matrix['results'] if r['task']['setting']=='default' and r['task']['arm'] in ('full','plain_concat')}
    job_ids=[x['job_id'] for x in config['jobs']]
    if len(job_ids)!=18 or len(set(job_ids))!=18 or set(job_ids)!=set(source):raise RuntimeError('Require exactly the eighteen fixed diagnostic job identities')
    for job in config['jobs']:
        r=source.get(job['job_id'])
        if r is None or r['task']!=job['task'] or r['complete']['checkpoint_SHA256']!=job['complete']['checkpoint_SHA256'] or r['source_folder']!=job['source_folder']:raise RuntimeError('Registered receiver identity changed: '+job['job_id'])
        for name in ('best.pt','protocol.json','complete.json','valid_predictions.csv'):
            if not (Path(r['source_folder'])/name).is_file():raise FileNotFoundError(str(Path(r['source_folder'])/name))
    out.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(str(out)).free<.75*2**30:raise RuntimeError('Need at least .75 GiB for diagnosis outputs; no checkpoints will be written')
    reg=out/'REGISTRATION.json'
    if reg.exists() and read(reg)!=config:raise RuntimeError('Preserve prior registration; choose a new output')
    if not reg.exists():write(reg,config)
    write(out/'PREFLIGHT.json',dict(status='passed',original_training_runs_verified=126,diagnostic_jobs=18,checkpoint_pins=[r['complete']['checkpoint_SHA256'] for r in config['jobs']],training_performed=False,TEST_used=False,matrix_SHA256=sha(mf)))
    event('preflight_passed',existing_training_runs=126,diagnostic_jobs=18,new_training=0,output=str(out))
    return config,reg

def preserve(folder,out,history):
    if folder.is_symlink() or os.path.commonpath([str(folder.resolve()),str(out.resolve())])!=str(out.resolve()):raise RuntimeError('Unexpected partial output path preserved')
    if folder.exists():
        target=history/'partial_jobs'/folder.name;target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():raise RuntimeError('Partial backup target exists')
        os.rename(str(folder),str(target));event('partial_job_preserved',backup=str(target))

def rows_done(folder):
    p=folder/'per_example.jsonl'
    if not p.exists():return 0
    with p.open(encoding='utf8',errors='replace') as f:return sum(bool(x.strip()) for x in f)

def linux_runtime():
    return os.name=='posix' and Path('/proc').is_dir()

def main(a):
    if not linux_runtime():raise RuntimeError('Formal batch runs inside the existing Linux AutoDL project')
    if not a.gpus or len(set(a.gpus))!=len(a.gpus) or any(not x.isdigit() for x in a.gpus):raise ValueError('Unique numeric GPU IDs required')
    active=active_processes(ROOT)
    if active:raise RuntimeError('Another project task is active; no changes made: '+json.dumps(active))
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    if a.check_only:preflight(a,out);return 0
    stamp=time.strftime('%Y%m%d_%H%M%S')+'_'+str(os.getpid());history=out/'history'/stamp;locks=[];live={};oldsignals={}
    state=dict(status='preflight',started=time.strftime('%Y-%m-%d %H:%M:%S'),results=[],failures=[],training_performed=False,TEST_used=False,expected_jobs=18)
    def stop(sig,frame):raise KeyboardInterrupt('Signal '+str(sig))
    try:
        for p in (ROOT/'outputs/ACTIVE_PIPELINE.lock',ROOT/'outputs/MANUSCRIPT_READY_V2.lock'):
            locks.append((p,acquire_lock(p,history/'locks')))
        if active_processes(ROOT):raise RuntimeError('Concurrent project process appeared')
        history.mkdir(parents=True,exist_ok=True)
        if (out/'STATUS.json').exists():shutil.copyfile(str(out/'STATUS.json'),str(history/'STATUS_before.json'))
        for sig in (signal.SIGTERM,signal.SIGINT):oldsignals[sig]=signal.signal(sig,stop)
        config,registration=preflight(a,out)
        from collect_manuscript_ready_v2 import validate_job,collect,pack
        pending=[]
        for job in config['jobs']:
            folder=out/'jobs'/job['job_id']
            try:
                validate_job(folder,job,registration)
                state['results'].append(dict(job_id=job['job_id'],status='existing_verified'));event('job_reused',job=job['job_id'])
            except Exception as exc:
                if folder.exists():preserve(folder,out,history)
                pending.append(job)
        state['status']='running';last=0.
        while pending or live:
            for gpu in a.gpus:
                if gpu in live or not pending:continue
                job=pending.pop(0);folder=out/'jobs'/job['job_id'];log=out/'logs'/(stamp+'_'+job['job_id']+'.log');log.parent.mkdir(parents=True,exist_ok=True)
                cmd=[sys.executable,str(ROOT/'code/explain_receiver_v2.py'),'--registration',str(registration),'--job-id',job['job_id'],'--out',str(folder),'--base-root',a.base_root,'--device','cuda:0']
                stream=log.open('w',encoding='utf8');env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',PYTHONFAULTHANDLER='1')
                try:p=subprocess.Popen(cmd,cwd=str(ROOT),env=env,stdout=stream,stderr=subprocess.STDOUT)
                except BaseException:stream.close();raise
                live[gpu]=dict(p=p,stream=stream,job=job,folder=folder,log=log);event('job_started',job=job['job_id'],pid=p.pid,gpu=gpu,log=str(log))
            for gpu,x in list(live.items()):
                rc=x['p'].poll()
                if rc is None:continue
                x['stream'].close();del live[gpu]
                try:
                    if rc:raise RuntimeError('Child returncode '+str(rc))
                    validate_job(x['folder'],x['job'],registration)
                    state['results'].append(dict(job_id=x['job']['job_id'],status='completed'));event('job_completed',job=x['job']['job_id'])
                except Exception as exc:
                    state['failures'].append(dict(job_id=x['job']['job_id'],error=repr(exc),log=str(x['log'])));event('job_failed',job=x['job']['job_id'],error=repr(exc),log=str(x['log']))
            if time.monotonic()-last>=30:
                state['running']=[dict(gpu=gpu,pid=x['p'].pid,job=x['job']['job_id'],rows=rows_done(x['folder'])) for gpu,x in live.items()]
                write(out/'STATUS.json',state);event('batch_progress',completed=len(state['results']),failed=len(state['failures']),pending=len(pending),running=state['running']);last=time.monotonic()
            if live or pending:time.sleep(1)
        state.update(status='collecting',running=[]);write(out/'STATUS.json',state)
        report=collect(out,registration,a.config)
        success=report['verified_jobs']==18 and not report['issues'] and not state['failures']
        state.update(status='completed' if success else 'partial_or_failed',finished=time.strftime('%Y-%m-%d %H:%M:%S'));write(out/'STATUS.json',state)
        archive=pack(out,Path(a.config));write(out/'COLLECTION_RECEIPT.json',dict(status=report['status'],archive=archive,verified_jobs=report['verified_jobs'],training_performed=False,TEST_locked=True))
        event('manuscript_ready_batch_finished',status=state['status'],verified_jobs=report['verified_jobs'],new_training=0,TEST_used=False,archive=archive)
        return 0 if success else 1
    except BaseException as exc:
        state.update(status='interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed',error=repr(exc),finished=time.strftime('%Y-%m-%d %H:%M:%S'));write(out/'STATUS.json',state)
        event('batch_failed',error=repr(exc),new_training=0)
        return 1
    finally:
        for x in live.values():
            if x['p'].poll() is None:
                x['p'].terminate()
                try:x['p'].wait(timeout=15)
                except subprocess.TimeoutExpired:x['p'].kill();x['p'].wait()
            x['stream'].close()
        for sig,old in oldsignals.items():signal.signal(sig,old)
        for p,identity in reversed(locks):release_lock(p,identity)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',default=str(ROOT/'configs/manuscript_ready_v2.json'));p.add_argument('--output',default=str(ROOT/'outputs/manuscript_ready_v2'));p.add_argument('--base-root',default=os.environ.get('BASE_ROOT','/root/DA_GSCE_ChineseFrontend_20261209'));p.add_argument('--gpus',nargs='+',default=['0','1']);p.add_argument('--check-only',action='store_true');a=p.parse_args();raise SystemExit(main(a))
