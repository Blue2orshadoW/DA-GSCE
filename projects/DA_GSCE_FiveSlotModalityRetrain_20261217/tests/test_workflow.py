# -*- coding: utf-8 -*-
'''Workflow integrity QA using temporary SYNTHETIC artifacts, never research runs.'''
from pathlib import Path
import csv,gzip,hashlib,json,os,subprocess,sys,tempfile,unittest
import numpy as np
from unittest import mock
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code'))
import workflow
from common import read,write,sha,write_csv
from summarize import metric_values,inspect_job

QA_ROOT=ROOT/'QA/TEMP_OUTPUTS_NOT_RESEARCH'
QA_ROOT.mkdir(parents=True,exist_ok=True)


def rejected(call):
    try:return not call()
    except (RuntimeError,ValueError,KeyError,OSError):return True


def completion_fixture(out):
    '''A format-only fixture. best.pt is intentionally NOT a model checkpoint.'''
    out=Path(out)
    job=workflow.make_jobs(out,['CH_SIMS'],[2026])[0]
    f=Path(job['out']);f.mkdir(parents=True)
    write(out/'SYNTHETIC_TEST_ONLY.json',dict(scope='format-only workflow QA',research_results=False))
    n=456;y=np.linspace(-.9,.9,n);p=y+.02*np.sin(np.arange(n))
    rows=[dict(id='QA_VIDEO_%03d$_$QA_%04d'%(i//8,i),source_id='QA_VIDEO_%03d'%(i//8),
               y=float(y[i]),prediction=float(p[i]),absolute_error=float(abs(y[i]-p[i])))for i in range(n)]
    met=metric_values('CH_SIMS',y,p)
    (f/'best.pt').write_bytes(b'SYNTHETIC_TEST_ONLY_NOT_A_MODEL_CHECKPOINT')
    core=workflow.training_code()
    resource=dict(datasets=dict(CH_SIMS=dict(cache=dict(manifest_SHA256='QA_CACHE_SHA'),
        bert=dict(files_SHA256={'pytorch_model.bin':'QA_BERT_SHA'}))))
    config=dict(dataset=job['dataset'],arm=job['arm'],seed=job['seed'],job_id=job['job_id'],
        code_SHA256={k:v for k,v in core.items()if k.startswith('code/')},
        original_code_SHA256=read(ROOT/'configs/original_code_SHA256.json'),
        cache_manifest_SHA256='QA_CACHE_SHA',BERT_files_SHA256={'pytorch_model.bin':'QA_BERT_SHA'},
        smoke=False,TEST_used=False,scope='SYNTHETIC format-only test fixture',
        actual_head=dict(input=320,hidden=77),selection='complete VALID minimum native MAE; improvement >1e-6; patience6',
        precision='FP32; TF32 disabled',TRAIN_N=1368,VALID_N=456,epochs=32,patience=6,
        lr=5e-4,bert_lr=2e-5,weight_decay=1e-4,batch_size=4,accumulation=8,eval_batch_size=4)
    write(f/'config.json',config)
    write(f/'initial_state.json',dict(initial_state_SHA256='f'*64))
    write_csv(f/'sample_order.csv',[dict(split='valid',index=i,id=r['id'],source_id=r['source_id'])for i,r in enumerate(rows)])
    write_csv(f/'valid_predictions.csv',rows)
    np.savez_compressed(f/'valid_representations.npz',ids=np.asarray([r['id']for r in rows]),
        y=y.astype(np.float32),z320=np.zeros((n,320),np.float32),hidden77=np.zeros((n,77),np.float32))
    epoch=dict(epoch=1,TRAIN_MAE=.1,VALID=met,selected=True,epoch_seconds=.01,elapsed_seconds=.01)
    (f/'metrics.jsonl').write_text(json.dumps(epoch)+'\n',encoding='utf-8')
    write(f/'history.json',[epoch]);write(f/'train_order_SHA_by_epoch.json',{'1':'QA_ORDER_SHA'})
    (f/'epochs').mkdir()
    with gzip.open(f/'epochs/valid_epoch_001.csv.gz','wt',encoding='utf-8',newline='')as gz:
        w=csv.DictWriter(gz,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    complete=dict(status='completed',dataset=job['dataset'],arm=job['arm'],seed=job['seed'],job_id=job['job_id'],
        VALID=met,selected_epoch=1,epochs_trained=1,epoch_predictions_saved=1,
        parameters=dict(registered=1000,trainable=100),initial_state_SHA256='f'*64,
        checkpoint_SHA256=sha(f/'best.pt'),full_state_SHA256='e'*64,
        selected_reload_MAE_gap=0.,selected_reload_prediction_max_gap=0.,seconds=.01,
        smoke=False,TEST_used=False,training_performed=False,
        scope='SYNTHETIC TEST ONLY; no model training')
    complete['artifacts_SHA256']={str(p.relative_to(f)):sha(p)for p in f.rglob('*')if p.is_file()and p.suffix!='.pt'and p.name!='COMPLETE.json'}
    write(f/'COMPLETE.json',complete)
    return job,core,resource


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix='workflow_',dir=str(QA_ROOT))
        self.path=Path(self.tmp.name).resolve()
        self.assertTrue(str(self.path).startswith(str(QA_ROOT.resolve())+os.sep))
    def tearDown(self):self.tmp.cleanup()

    def test_01_registered_matrix_has_complete_four_arm_pairs(self):
        jobs=workflow.make_jobs(self.path,['CH_SIMS','CH_SIMSV2','MOSI'],[2026,2027,2028])
        self.assertEqual(len(jobs),36)
        self.assertEqual(len({j['job_id']for j in jobs}),36)
        self.assertEqual(len({j['out']for j in jobs}),36)
        for ds in ['CH_SIMS','CH_SIMSV2','MOSI']:
            for seed in [2026,2027,2028]:
                self.assertEqual({j['arm']for j in jobs if j['dataset']==ds and j['seed']==seed},set(workflow.ARMS))
        self.assertEqual(len(workflow.make_jobs(self.path,['MOSI'],[2026])),4)

    def test_02_second_process_cannot_hold_same_workflow_lock(self):
        code='import sys;sys.path.insert(0,'+repr(str(ROOT/'code'))+');import workflow;from pathlib import Path\n'
        code+='try:\n with workflow.locked(Path('+repr(str(self.path))+')):pass\nexcept RuntimeError:sys.exit(73)\n'
        with workflow.locked(self.path):
            r=subprocess.run([sys.executable,'-c',code],stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=30)
            self.assertEqual(r.returncode,73,r.stderr.decode(errors='replace'))
        r=subprocess.run([sys.executable,'-c',code],stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=30)
        self.assertEqual(r.returncode,0,r.stderr.decode(errors='replace'))

    def test_03_interrupted_fit_is_preserved_losslessly(self):
        job=workflow.make_jobs(self.path,['MOSI'],[2026])[0];p=Path(job['out']);p.mkdir(parents=True)
        (p/'history.json').write_bytes(b'NOT_RESEARCH_QA_HISTORY');(p/'best.pt').write_bytes(b'NOT_RESEARCH_QA_PARTIAL_CHECKPOINT')
        expected={f.name:sha(f)for f in p.iterdir()}
        workflow.preserve_partial(job,self.path)
        self.assertFalse(p.exists())
        backups=list((self.path/'attempt_backups').iterdir());self.assertEqual(len(backups),1)
        self.assertEqual(expected,{f.name:sha(f)for f in backups[0].iterdir()})

    def test_04_out_of_root_partial_move_is_rejected(self):
        output=self.path/'inside';output.mkdir();outside=self.path/'outside';outside.mkdir();(outside/'marker').write_text('QA')
        with self.assertRaises(RuntimeError):workflow.preserve_partial(dict(job_id='QA',out=str(outside)),output)
        self.assertTrue((outside/'marker').is_file())

    def test_05_complete_reuse_accepts_consistent_artifacts(self):
        job,core,res=completion_fixture(self.path)
        self.assertTrue(workflow.complete_ok(job,core,res))
        audit,run,pred,epochs=inspect_job(job,verify_checkpoint=True)
        self.assertEqual(audit['status'],'completed',audit['errors'])
        self.assertEqual(len(pred),456);self.assertEqual(run['N'],456)

    def test_06_checkpoint_corruption_is_rejected(self):
        job,core,res=completion_fixture(self.path);(Path(job['out'])/'best.pt').write_bytes(b'CORRUPTED_QA_ONLY')
        self.assertTrue(rejected(lambda:workflow.complete_ok(job,core,res)))

    def test_07_changed_input_or_training_code_is_rejected(self):
        job,core,res=completion_fixture(self.path)
        changed=json.loads(json.dumps(res));changed['datasets']['CH_SIMS']['cache']['manifest_SHA256']='CHANGED'
        self.assertTrue(rejected(lambda:workflow.complete_ok(job,core,changed)))
        altered=dict(core);altered['code/train.py']='CHANGED'
        self.assertTrue(rejected(lambda:workflow.complete_ok(job,altered,res)))

    def test_08_incomplete_and_smoke_do_not_count_as_formal(self):
        job,core,res=completion_fixture(self.path)
        p=Path(job['out'])/'COMPLETE.json';record=read(p);record['smoke']=True;write(p,record)
        self.assertTrue(rejected(lambda:workflow.complete_ok(job,core,res)))
        p.unlink();self.assertFalse(workflow.complete_ok(job,core,res))

    def test_09_command_keeps_gpu_remapping_and_smoke_explicit(self):
        job=workflow.make_jobs(self.path,['CH_SIMSV2'],[2028])[2]
        argv=workflow.train_argv(job,self.path/'resources.json',False)
        self.assertEqual(argv[argv.index('--arm')+1],job['arm'])
        self.assertEqual(argv[argv.index('--device')+1],'cuda:0')
        self.assertNotIn('--smoke',argv)
        self.assertIn('--smoke',workflow.train_argv(job,self.path/'resources.json',True))
        self.assertNotIn('test',[str(x).lower()for x in argv])

    def test_10_prediction_artifact_corruption_forces_fit_restart(self):
        job,core,res=completion_fixture(self.path)
        self.assertTrue(workflow.clean_existing(job))
        (Path(job['out'])/'valid_predictions.csv').write_text('CORRUPTED_SYNTHETIC_QA',encoding='utf-8')
        self.assertFalse(workflow.clean_existing(job))
        self.assertFalse(workflow.complete_ok(job,core,res))
        workflow.preserve_partial(job,self.path)
        self.assertFalse(Path(job['out']).exists())
        backup=next((self.path/'attempt_backups').iterdir())
        self.assertEqual((backup/'valid_predictions.csv').read_text(encoding='utf-8'),'CORRUPTED_SYNTHETIC_QA')

    def test_11_actual_original_code_pins_are_verified(self):
        fake=self.path/'PIN_TEST_ONLY';(fake/'code').mkdir(parents=True);(fake/'configs').mkdir();(fake/'original/code').mkdir(parents=True)
        for name in ['train.py','common.py','modality_model.py','data_cache.py']:
            (fake/'code'/name).write_text('# synthetic file hashing QA',encoding='utf-8')
        original=fake/'original/code/model.py';original.write_text('# pinned synthetic content',encoding='utf-8')
        write(fake/'configs/original_code_SHA256.json',{'code/model.py':sha(original)})
        with mock.patch.object(workflow,'ROOT',fake):
            code=workflow.training_code();self.assertEqual(code['original/code/model.py'],sha(original))
            original.write_text('# modified synthetic content',encoding='utf-8')
            with self.assertRaises(RuntimeError):workflow.training_code()

    def test_12_status_before_registration_is_explicit(self):
        result=workflow.status(self.path)
        self.assertEqual(result['status'],'not_started')

    def test_13_duplicate_launcher_does_not_overwrite_running_state(self):
        write(self.path/'PIPELINE_STATUS.json',dict(status='running',qa_only=True,completed=2))
        write(self.path/'REGISTRATION.json',dict(scope='SYNTHETIC duplicate-lock QA only'))
        logs=self.path/'logs';logs.mkdir();(logs/'sentinel.log').write_text('LIVE_QA_LOG_MUST_NOT_CHANGE',encoding='utf-8')
        paths=[self.path/'PIPELINE_STATUS.json',self.path/'REGISTRATION.json',logs/'sentinel.log']
        before={str(p):sha(p)for p in paths}
        with workflow.locked(self.path):
            r=subprocess.run([sys.executable,str(ROOT/'code/workflow.py'),'run','--outputs',str(self.path),
                '--datasets','MOSI','--seeds','2026','--gpus','0'],stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=30)
        self.assertNotEqual(r.returncode,0)
        self.assertEqual(before,{str(p):sha(p)for p in paths})
        self.assertFalse((self.path/'WORKFLOW_FAILURE.json').exists())
        self.assertFalse((logs/'collect_after_failure.log').exists())
        self.assertFalse((self.path/'FINAL_STATUS.json').exists())


def main():
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(WorkflowTests))
    report=dict(status='passed'if result.wasSuccessful()else'failed',test_count=result.testsRun,
        failures=len(result.failures),errors=len(result.errors),
        scope='temporary synthetic workflow/collector-format integrity QA only; no training or research results',
        lock_platform=os.name,source_SHA256={n:sha(ROOT/'code'/n)for n in ['workflow.py','train.py','common.py']},
        temporary_root=str(QA_ROOT),synthetic_fixtures_deleted=True,TEST_used=False)
    write(ROOT/'QA/workflow_cpu.json',report)
    print(json.dumps(report,ensure_ascii=False))
    if not result.wasSuccessful():raise SystemExit(1)

if __name__=='__main__':main()
