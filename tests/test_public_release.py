"""Release-interface and metric checks; synthetic values only, no real data."""
import unittest,json,sys,subprocess,tempfile,csv,importlib.util
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
class PublicReleaseTests(unittest.TestCase):
 def call(self,*args):
  return subprocess.run([sys.executable,'-B',str(ROOT/'da_gsce.py'),*args],cwd=ROOT,capture_output=True,text=True,encoding='utf-8')
 def test_default_is_inventory_not_training(self):
  r=self.call();self.assertEqual(r.returncode,0,r.stderr);v=json.loads(r.stdout)
  self.assertFalse(v['assets_included']);self.assertEqual(v['datasets']['CH_SIMSV2']['VALID'],647)
 def test_dry_run_does_not_require_data_or_torch(self):
  r=self.call('train','--dataset','CH_SIMSV2','--data','work/missing.pkl','--bert','work/bert','--descriptions','work/description','--output','work/not_started','--print-command')
  self.assertEqual(r.returncode,0,r.stderr);v=json.loads(r.stdout);self.assertFalse(v['executed']);self.assertIn('plain_concat',v['command'])
 def test_mosi_requires_explicit_local_resources(self):
  r=self.call('train','--dataset','MOSI','--output','work/not_started')
  self.assertNotEqual(r.returncode,0);self.assertIn('requires --resources',r.stderr)
 def test_metrics_use_full_mae_and_nonzero_mosi_binary(self):
  spec=importlib.util.spec_from_file_location('metric_check',ROOT/'tools/score_csv.py')
  m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
  v=m.metrics([-1.,0.,1.],[-.8,2.,.8],'MOSI')
  self.assertEqual(v['N'],3);self.assertEqual(v['Non0_N'],2)
  self.assertAlmostEqual(v['MAE'],.8);self.assertEqual(v['Acc2'],1.);self.assertEqual(v['F1'],1.)
 def test_nonfinite_score_rejected(self):
  spec=importlib.util.spec_from_file_location('metric_check',ROOT/'tools/score_csv.py')
  m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
  with self.assertRaises(ValueError):m.metrics([-1.,1.],[float('nan'),.8],'MOSI')
if __name__=='__main__':unittest.main()
