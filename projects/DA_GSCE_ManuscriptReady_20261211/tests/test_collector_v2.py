"""Collector metadata/numerical-logic QA only; no trained model evaluation."""
import copy,csv,json,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'code'))
import collect_manuscript_ready_v2 as c
from diagnosis_protocol_v2 import get_predicate
QA=ROOT/'QA/collector_v2';QA.mkdir(parents=True,exist_ok=True)

class CollectorTests(unittest.TestCase):
    def fixture(self,tmp):
        root=Path(tmp);folder=root/'job';folder.mkdir();source=root/'source';source.mkdir();reg=root/'registration.json';reg.write_text('{}')
        with (source/'valid_predictions.csv').open('w',encoding='utf8',newline='') as f:
            w=csv.DictWriter(f,('id','y','prediction'));w.writeheader();w.writerow(dict(id='QA_ONLY_clip',y=.5,prediction=.2))
        r=dict(task=dict(dataset='CH_SIMS',arm='plain_concat'),complete=dict(checkpoint_SHA256='QA_PIN'),source_folder=str(source))
        shared=('explain_complete.py','hierarchy.py','model.py','receiver_complete.py','audit_receivers.py','checkpoint_io.py','dataio.py','profile_data.py','profiles.py')
        core=('scd.py','ccd_search.py','ccd_chinese.py','sensitivity.py','certificate.py')
        summary=dict(status='completed',protocol_version='source_separated_v2',N=1,full_VALID=True,dataset='CH_SIMS',receiver_arm='plain_concat',TEST_used=False,training_performed=False,epsilon=.05,numerical_guard=2e-5,predicate=get_predicate('CH_SIMS').metadata(),pins=dict(model_is_random_tiny=False,checkpoint_SHA256='QA_PIN',registration_SHA256='QA_PIN',saved_VALID_CSV_SHA256='QA_PIN',diagnosis_code_SHA256={n:'QA_PIN' for n in c.NAMES},shared_legacy_code_SHA256={n:'QA_PIN' for n in shared},diagnostic_core_SHA256={n:'QA_PIN' for n in core}))
        case=dict(index=0,id='QA_ONLY_clip',units_registered=14,units_present=2,prediction_native=.2,fine_certificate=dict(S=[0],K=[0],D=[1],S_status='point_verified',K_status='completion_bound_verified',D_status='minimum_cardinality_verified'),finite_check=dict(S_point_ok=True,S_native_score=.21,K=dict(counterexamples=0,actual_score_interval=[.19,.22]),D_solver_minimum_matches_exhaustive=True,D_witness_valid=True,D_native_score=0.,D_exhaustive_minimum_cardinality=1))
        c.write(folder/'summary.json',summary);c.write(folder/'VALID_REPLAY_GATE.json',dict(status='passed',N=1,full_VALID=True));(folder/'per_example.jsonl').write_text(json.dumps(case)+'\n')
        return folder,source,reg,r,summary,case
    def verify(self,folder,r,reg):
        with patch.object(c,'COUNTS',{'CH_SIMS':1}),patch.object(c,'sha',return_value='QA_PIN'):
            return c.validate_job(folder,r,reg)
    def test_valid_control_fixture(self):
        with tempfile.TemporaryDirectory(dir=str(QA)) as tmp:
            folder,src,reg,r,s,x=self.fixture(tmp);self.assertEqual(len(self.verify(folder,r,reg)[1]),1)
    def test_invalid_certificate_and_scope_rejected(self):
        with tempfile.TemporaryDirectory(dir=str(QA)) as tmp:
            folder,src,reg,r,s,x=self.fixture(tmp)
            mutations=[('S_score',lambda q:q['finite_check'].update(S_native_score=.4)),('K_interval',lambda q:q['finite_check']['K'].update(actual_score_interval=[.09,.22])),('D_minimum',lambda q:q['finite_check'].update(D_exhaustive_minimum_cardinality=2)),('D_no_flip',lambda q:q['finite_check'].update(D_native_score=.2)),('D_no_witness',lambda q:q['finite_check'].update(D_witness_valid=False)),('NaN',lambda q:q.update(prediction_native=float('nan'))),('duplicate_indices',lambda q:q['fine_certificate'].update(D=[1,1]))]
            for name,change in mutations:
                q=copy.deepcopy(x);change(q);(folder/'per_example.jsonl').write_text(json.dumps(q)+'\n')
                with self.subTest(name=name),self.assertRaises(ValueError):self.verify(folder,r,reg)
            (folder/'per_example.jsonl').write_text(json.dumps(x)+'\n')
            for name,change in [('tiny',lambda q:q['pins'].update(model_is_random_tiny=True)),('epsilon',lambda q:q.update(epsilon=.1)),('missing_core',lambda q:q['pins'].update(diagnostic_core_SHA256={})),('wrong_predicate',lambda q:q.update(predicate=get_predicate('MOSI').metadata()))]:
                q=copy.deepcopy(s);change(q);c.write(folder/'summary.json',q)
                with self.subTest(name=name),self.assertRaises(ValueError):self.verify(folder,r,reg)

if __name__=='__main__':
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(CollectorTests))
    c.write(QA/'RESULT.json',dict(status='passed' if result.wasSuccessful() else 'failed',tests_run=result.testsRun,failures=len(result.failures),errors=len(result.errors),bad_variants_rejected=11,scope='Synthetic metadata/numeric-validation QA, with SHA and N mocked; not trained receiver performance',training_performed=False,TEST_used=False))
    raise SystemExit(0 if result.wasSuccessful() else 1)
