"""Negative collection guards. All generated fixture values are QA, never results."""
from pathlib import Path
import csv,gzip,hashlib,json,sys,tarfile,tempfile,unittest
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code'))
import summarize
from collect import collect_results

class CollectionGuards(unittest.TestCase):
    def setUp(self):
        self.qa=ROOT/'QA';self.qa.mkdir(exist_ok=True)
        self.temp=tempfile.TemporaryDirectory(prefix='OUTPUTS_NOT_RESEARCH_collector_',dir=str(self.qa))
        self.out=Path(self.temp.name).resolve()
        self.out.relative_to(self.qa.resolve())
    def tearDown(self):
        self.out.relative_to(self.qa.resolve())
        self.temp.cleanup()
    def test_missing_default_matrix_is_not_complete(self):
        r=collect_results(self.out,make_plots=False)
        self.assertEqual(r['expected_runs'],36)
        self.assertEqual(r['complete_runs'],0)
        self.assertEqual(r['status'],'partial_or_failed')
        self.assertFalse(r['full_default_matrix_complete'])
        with tarfile.open(r['archive'],'r:gz') as t:
            self.assertIn('results/FINAL_STATUS.json',t.getnames())
            self.assertFalse(any(x.endswith(('.pt','.pth','.pkl','.bin','.safetensors')) for x in t.getnames()))
    def test_smoke_even_with_a_completed_marker_cannot_count(self):
        jobs=[]
        for arm in summarize.ARMS:
            f=self.out/'runs'/'CH_SIMS'/arm/'seed_2026';f.mkdir(parents=True)
            jobs.append(dict(dataset='CH_SIMS',arm=arm,seed=2026,job_id='QA_'+arm,out=str(f)))
        f=Path(jobs[0]['out']);(f/'epochs').mkdir()
        (f/'best.pt').write_bytes(b'NOT_A_MODEL__SYNTHETIC_QA_ONLY')
        pred=[dict(id='QA_0',source_id='QA_source',y=-1.,prediction=-.9,absolute_error=.1),dict(id='QA_1',source_id='QA_source',y=1.,prediction=.9,absolute_error=.1)]
        summarize.write_csv(f/'valid_predictions.csv',pred)
        met=summarize.metric_values('CH_SIMS',[-1,1],[-.9,.9])
        summarize.write_json(f/'COMPLETE.json',dict(status='completed',dataset='CH_SIMS',arm='all_sources',seed=2026,job_id='QA_all_sources',VALID=met,selected_epoch=1,epochs_trained=1,parameters=dict(registered=1,trainable=1),initial_state_SHA256='QA_ONLY',checkpoint_SHA256=summarize.sha256(f/'best.pt'),TEST_used=False))
        summarize.write_json(f/'config.json',dict(smoke=True,synthetic_QA=True,TEST_used=False))
        summarize.write_json(f/'initial_state.json',dict(initial_state_SHA256='QA_ONLY'))
        summarize.write_csv(f/'sample_order.csv',[dict(id='QA_0',source_id='QA_source')])
        (f/'metrics.jsonl').write_text(json.dumps(dict(epoch=1,TRAIN_MAE=.1,VALID=met,selected=True))+'\n',encoding='utf-8')
        with gzip.open(f/'epochs/valid_epoch_001.csv.gz','wt',encoding='utf-8') as g:g.write('id\nQA_0\nQA_1\n')
        np.savez_compressed(f/'valid_representations.npz',ids=np.asarray(['QA_0','QA_1']),z320=np.zeros((2,320)),hidden77=np.zeros((2,77)))
        registration=self.out/'REGISTRATION.json';summarize.write_json(registration,dict(jobs=jobs,synthetic_QA=True))
        r=collect_results(self.out,registration,make_plots=False)
        self.assertEqual(r['complete_runs'],0)
        self.assertEqual(r['status'],'partial_or_failed')
        audit=summarize.read_json(self.out/'summary/JOB_AUDIT.json')
        self.assertTrue(any('Smoke/limited' in e for e in audit[0]['errors']))
        self.assertTrue(any('Not full VALID' in e for e in audit[0]['errors']))
    def test_registration_requires_all_four_arms(self):
        p=self.out/'REGISTRATION.json';summarize.write_json(p,dict(jobs=[dict(dataset='CH_SIMS',arm='all_sources',seed=2026,job_id='QA',out='runs/QA')]))
        r=collect_results(self.out,p,make_plots=False)
        self.assertEqual(r['status'],'partial_or_failed')
        self.assertFalse(r['registered_stage_complete'])
        final=summarize.read_json(self.out/'FINAL_STATUS.json')
        self.assertIn('complete four-arm pair',final['error'])
    def test_metric_boundaries_are_registered_not_best_looking(self):
        m=summarize.metric_values('MOSI',[-.5,.5,1.],[0.,0.,1.])
        self.assertEqual(m['Acc3'],1.)
        m=summarize.metric_values('CH_SIMS',[-.1,.1,.11],[-.1,.1,.11])
        self.assertEqual(m['Acc3'],1.)

if __name__=='__main__':unittest.main()