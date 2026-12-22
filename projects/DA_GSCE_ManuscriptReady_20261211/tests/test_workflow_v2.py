"""Synthetic workflow control tests only: no inference, fitting, or TEST."""
import contextlib,copy,hashlib,io,json,tarfile,tempfile,unittest,sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code'))
import run_manuscript_ready_v2 as m
import training_registry_v2 as registry
import collect_manuscript_ready_v2 as collector
import workflow_support_v2 as workflow
QA=ROOT/'QA/workflow_v2';QA.mkdir(parents=True,exist_ok=True)
DS=('CH_SIMS','CH_SIMSV2','MOSI');SEEDS=(2026,2027,2028)
ARMS=('full','frozen_text','no_description','no_av_context','plain_concat','no_T','no_A_GA','no_V_GV','no_GA','no_GV')
SENS=('lr_low','lr_high','head64','head256')


def fixture(root):
    root=Path(root);out=root/'outputs';matrix=out/'matrix';matrix.mkdir(parents=True)
    result=[]
    for ds in DS:
        tasks=[(setting,arm,seed) for setting,arms in [('default',ARMS)]+[(s,('full',)) for s in SENS] for arm in arms for seed in SEEDS]
        for setting,arm,seed in tasks:
            task=dict(dataset=ds,setting=setting,arm=arm,seed=seed,lr=.0005,head_width=128,index=len(result))
            folder=matrix/ds/setting/arm/('seed_'+str(seed))
            r=dict(task=task,status='completed',source_folder=str(folder),complete={'checkpoint_SHA256':'QA_NO_WEIGHTS_FOR_UNSCHEDULED_GROUP'})
            if setting=='default' and arm in ('full','plain_concat'):
                folder.mkdir(parents=True)
                (folder/'best.pt').write_bytes(('SYNTHETIC_CONTROL_FIXTURE_NOT_MODEL_WEIGHTS:'+ds+arm+str(seed)).encode())
                r['complete']['checkpoint_SHA256']=m.sha(folder/'best.pt')
                m.write(folder/'complete.json',dict(status='SYNTHETIC_QA_ONLY_NOT_RESEARCH'))
                m.write(folder/'protocol.json',dict(phase='synthetic_workflow_control_QA_no_inference',TEST_used=False))
                (folder/'valid_predictions.csv').write_text('id,y,prediction\nSYNTHETIC_NOT_A_REAL_SAMPLE,0,0\n',encoding='utf8')
            result.append(r)
    assert len(result)==126
    payload=dict(status='completed',result_count=126,expected_tasks=126,failures=[],blocked_datasets=[],results=result,TEST_used=False,scope='SYNTHETIC_WORKFLOW_QA_ONLY')
    m.write(matrix/'all_RESULTS.json',payload)
    m.write(out/'PIPELINE_STATUS.json',dict(status='SYNTHETIC_ORIGINAL_PIPELINE_MUST_REMAIN_UNCHANGED'))
    jobs=[]
    for r in result:
        task=r['task']
        if task['setting']=='default' and task['arm'] in ('full','plain_concat'):
            d=copy.deepcopy(r);d['job_id']=task['dataset']+'__'+task['arm']+'__'+str(task['seed']);jobs.append(d)
    assert len(jobs)==18
    config=dict(version='SYNTHETIC_CONTROL_QA_NOT_RESEARCH',accepted_matrix_SHA256=m.sha(matrix/'all_RESULTS.json'),jobs=jobs,selection_scope='synthetic_test_only')
    path=root/'configs/workflow_fixture.json';m.write(path,config)
    formal=[dict(qa=False,row=dict(checkpoint_file_rehashed=True,scope='SYNTHETIC_QA_STUB')) for _ in range(126)]
    args=SimpleNamespace(config=str(path),output=str(out/'manuscript_ready_v2'),base_root='SYNTHETIC_NO_BASE_MODEL',gpus=['0','1'],check_only=False)
    return args,config,formal


def protected_hashes(root):
    root=Path(root);targets=list((root/'outputs/matrix').rglob('*'))+[root/'outputs/PIPELINE_STATUS.json']
    return {str(p.relative_to(root)):m.sha(p) for p in targets if p.is_file()}


class WorkflowTests(unittest.TestCase):
    def test_preflight_exact_18_and_no_original_changes(self):
        with tempfile.TemporaryDirectory(dir=str(QA)) as tmp:
            root=Path(tmp);a,c,formal=fixture(root);before=protected_hashes(root)
            with patch.object(m,'ROOT',root),patch.object(registry,'load_matrix',return_value=(formal,[],[])),patch.object(m.shutil,'disk_usage',return_value=SimpleNamespace(free=2**40)),contextlib.redirect_stdout(io.StringIO()):
                got,reg=m.preflight(a,Path(a.output))
            self.assertEqual(len(got['jobs']),18);self.assertTrue(reg.is_file())
            self.assertEqual(protected_hashes(root),before)
            d=m.read(Path(a.output)/'PREFLIGHT.json');self.assertEqual(d['diagnostic_jobs'],18);self.assertFalse(d['training_performed'])

    def invalid_preflight(self,mutate,exception=RuntimeError):
        with tempfile.TemporaryDirectory(dir=str(QA)) as tmp:
            root=Path(tmp);a,c,formal=fixture(root);mutate(root,a,c)
            m.write(a.config,c);before=protected_hashes(root)
            with patch.object(m,'ROOT',root),patch.object(registry,'load_matrix',return_value=(formal,[],[])),patch.object(m.shutil,'disk_usage',return_value=SimpleNamespace(free=2**40)),contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(exception):m.preflight(a,Path(a.output))
            self.assertEqual(protected_hashes(root),before)

    def test_preflight_duplicate_job_rejected(self):
        self.invalid_preflight(lambda root,a,c:c['jobs'].__setitem__(-1,copy.deepcopy(c['jobs'][0])))

    def test_preflight_task_drift_rejected(self):
        self.invalid_preflight(lambda root,a,c:c['jobs'][0]['task'].__setitem__('seed',9999))

    def test_preflight_source_path_drift_rejected(self):
        self.invalid_preflight(lambda root,a,c:c['jobs'][0].__setitem__('source_folder',str(root/'OTHER_QA_FOLDER')))

    def test_preflight_checkpoint_pin_drift_rejected(self):
        self.invalid_preflight(lambda root,a,c:c['jobs'][0]['complete'].__setitem__('checkpoint_SHA256','0'*64))

    def test_preflight_missing_weight_rejected(self):
        self.invalid_preflight(lambda root,a,c:(Path(c['jobs'][0]['source_folder'])/'best.pt').unlink(),FileNotFoundError)

    def test_preflight_changed_matrix_rejected(self):
        self.invalid_preflight(lambda root,a,c:(root/'outputs/matrix/all_RESULTS.json').write_text('{}',encoding='utf8'))

    def orchestration(self,fail_one=False,reuse_one=False,interrupt=False):
        with tempfile.TemporaryDirectory(dir=str(QA)) as tmp:
            root=Path(tmp);a,config,formal=fixture(root);out=Path(a.output)
            partial_ids=[config['jobs'][0]['job_id'],config['jobs'][1]['job_id']]
            for job_id in partial_ids:
                f=out/'jobs'/job_id;f.mkdir(parents=True);(f/'per_example.jsonl').write_text('SYNTHETIC_PARTIAL_NOT_INFERENCE\n',encoding='utf8')
            if reuse_one:
                f=out/'jobs'/config['jobs'][2]['job_id'];f.mkdir(parents=True);m.write(f/'summary.json',{'QA_complete_stub':True})
            before=protected_hashes(root);calls=[];processes=[]
            def fake_validate(folder,job,registration):
                p=Path(folder)/'summary.json'
                if not p.exists() or m.read(p).get('QA_complete_stub') is not True:raise ValueError('Synthetic missing/failed marker')
                return dict(scope='SYNTHETIC_CONTROL_STUB_NO_INFERENCE'),[],[]
            class FakeProcess:
                def __init__(self,cmd,**kwargs):
                    self.pid=9999000+len(calls);self.terminated=False;self.killed=False
                    self.rc=None if interrupt else (1 if fail_one and not calls else 0)
                    calls.append(cmd);processes.append(self)
                    if Path(cmd[1]).name!='explain_receiver_v2.py':raise AssertionError('A trainer/other executable was called')
                    self.folder=Path(cmd[cmd.index('--out')+1]);self.folder.mkdir(parents=True)
                    m.write(self.folder/'summary.json',{'QA_complete_stub':self.rc==0})
                    (self.folder/'per_example.jsonl').write_text('SYNTHETIC_CONTROL_STUB\n',encoding='utf8')
                def poll(self):return self.rc
                def terminate(self):self.terminated=True
                def kill(self):self.killed=True
                def wait(self,timeout=None):self.rc=-15;return self.rc
            def fake_collect(output,registration,conf):
                verified=sum((out/'jobs'/x['job_id']/'summary.json').exists() and m.read(out/'jobs'/x['job_id']/'summary.json').get('QA_complete_stub') is True for x in config['jobs'])
                return dict(status='SYNTHETIC_CONTROL_RESULT_NOT_RESEARCH',verified_jobs=verified,issues=[] if verified==18 else [{'scope':'SYNTHETIC_FAILURE'}])
            def fake_pack(output,conf):
                target=Path(output)/'DA_GSCE_ManuscriptReady_review.tar.gz'
                with tarfile.open(target,'w:gz') as t:t.add(out/'STATUS.json',arcname='STATUS.json',recursive=False)
                return dict(path=str(target),bytes=target.stat().st_size,SHA256=m.sha(target),scope='SYNTHETIC_CONTROL_STUB_NO_INFERENCE')
            sleep_effect=(lambda seconds:(_ for _ in ()).throw(KeyboardInterrupt('SYNTHETIC_INTERRUPT'))) if interrupt else (lambda seconds:None)
            with patch.object(m,'ROOT',root),patch.object(m,'linux_runtime',return_value=True),patch.object(m,'active_processes',return_value=[]),patch.object(registry,'load_matrix',return_value=(formal,[],[])),patch.object(m.shutil,'disk_usage',return_value=SimpleNamespace(free=2**40)),patch.object(collector,'validate_job',side_effect=fake_validate),patch.object(collector,'collect',side_effect=fake_collect),patch.object(collector,'pack',side_effect=fake_pack),patch.object(m.subprocess,'Popen',FakeProcess),patch.object(m.time,'sleep',side_effect=sleep_effect),contextlib.redirect_stdout(io.StringIO()):
                result=m.main(a)
            self.assertEqual(protected_hashes(root),before)
            self.assertFalse((root/'outputs/ACTIVE_PIPELINE.lock').exists());self.assertFalse((root/'outputs/MANUSCRIPT_READY_V2.lock').exists())
            self.assertEqual(len(list((out/'history').rglob('per_example.jsonl'))),2)
            state=m.read(out/'STATUS.json')
            self.assertTrue(all(Path(cmd[1]).name=='explain_receiver_v2.py' for cmd in calls))
            if interrupt:
                self.assertEqual(result,1);self.assertEqual(state['status'],'interrupted');self.assertTrue(all(p.terminated for p in processes));self.assertFalse(any(p.killed for p in processes))
            else:
                self.assertEqual(len(calls),17 if reuse_one else 18)
                self.assertEqual(result,1 if fail_one else 0);self.assertEqual(state['status'],'partial_or_failed' if fail_one else 'completed')
                self.assertEqual(len(state['results']),17 if fail_one else 18);self.assertEqual(len(state['failures']),1 if fail_one else 0)
                with tarfile.open(out/'DA_GSCE_ManuscriptReady_review.tar.gz','r:gz') as t:packed=json.load(t.extractfile('STATUS.json'))
                self.assertEqual(packed['status'],state['status'])

    def test_main_18_success_no_training_or_original_changes(self):self.orchestration()
    def test_main_single_failure_stays_partial(self):self.orchestration(fail_one=True)
    def test_main_existing_complete_is_reused(self):self.orchestration(reuse_one=True)
    def test_interrupt_only_stops_own_stubs_and_releases_locks(self):self.orchestration(interrupt=True)

    def test_live_process_prevents_any_launch(self):
        with tempfile.TemporaryDirectory(dir=str(QA)) as tmp:
            root=Path(tmp);a,c,formal=fixture(root);before=protected_hashes(root)
            with patch.object(m,'ROOT',root),patch.object(m,'linux_runtime',return_value=True),patch.object(m,'active_processes',return_value=[{'pid':9999888,'scope':'SYNTHETIC_LIVE_PROCESS'}]),patch.object(m.subprocess,'Popen') as launch:
                with self.assertRaises(RuntimeError):m.main(a)
                launch.assert_not_called()
            self.assertEqual(protected_hashes(root),before)
            self.assertFalse((root/'outputs/ACTIVE_PIPELINE.lock').exists())

if __name__=='__main__':
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(WorkflowTests)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    report=dict(status='passed' if result.wasSuccessful() else 'failed',testsRun=result.testsRun,failures=len(result.failures),errors=len(result.errors),scope='Synthetic scheduler/preflight control-flow QA only; registry verification, inference validator, subprocess, collection and archive are mocked; not research performance or GPU inference',python=sys.version,training_performed=False,inference_performed=False,TEST_used=False,success_18_jobs_tested=True,single_failure_not_misreported_as_complete=True,original_matrix_pipeline_weight_files_unchanged=True,partial_outputs_preserved=True,locks_released=True,only_explanation_entry_launched=True)
    m.write(QA/'RESULT.json',report)
    raise SystemExit(0 if result.wasSuccessful() else 1)
