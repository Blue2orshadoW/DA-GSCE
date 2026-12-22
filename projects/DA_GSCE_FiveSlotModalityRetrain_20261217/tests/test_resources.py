"""Resource I/O unit tests. Fixtures are synthetic and are not model results."""
import importlib.util,json,os,sys,unittest,uuid
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code'))
import resources
class ResourceTests(unittest.TestCase):
 def folder(self):
  p=ROOT/'QA/resource_unit_fixtures'/uuid.uuid4().hex;p.mkdir(parents=True);return p
 def pins_and_bert(self):
  p=self.folder();files={'config.json':json.dumps({'hidden_size':768,'num_hidden_layers':12}),'vocab.txt':'fixture-only; not a real vocabulary','pytorch_model.bin':'fixture-only; never loaded by a model'}
  for name,text in files.items():(p/name).write_text(text,encoding='utf-8')
  return p,{'datasets':{'MOSI':{'bert_files_SHA256':{name:resources.sha(p/name)for name in files}}}}
 def test_aliases_include_registered_mounts(self):
  found={p.as_posix().replace('\\','/') for p in resources.path_aliases('/autodl-fs/data/MMSA/bert-base-chinese')}
  self.assertIn('/root/autodl-fs/MMSA/bert-base-chinese',found)
  self.assertIn('/autodl-fs/data/MMSA/bert-base-chinese',found)
 def test_disk_uses_pending_not_root_volume(self):
  a=resources.disk_requirement(36);b=resources.disk_requirement(9)
  self.assertGreater(a['required_GiB'],b['required_GiB']);self.assertGreater(a['required_GiB'],6);self.assertLess(a['required_GiB'],7)
  self.assertRaises(ValueError,resources.disk_requirement,-1)
 def test_bin_only_hash_audit_is_not_forward(self):
  p,pins=self.pins_and_bert();result=resources.audit_bert(p,'MOSI',pins)
  self.assertTrue(result['actual_pretrained_forward_pending_smoke'])
 def test_weight_drift_rejected(self):
  p,pins=self.pins_and_bert();(p/'pytorch_model.bin').write_bytes(b'changed')
  with self.assertRaisesRegex(ValueError,'SHA differs'):resources.audit_bert(p,'MOSI',pins)
 def test_safetensors_cannot_override_bin(self):
  p,pins=self.pins_and_bert();(p/'model.safetensors').write_bytes(b'fixture')
  with self.assertRaisesRegex(ValueError,'override'):resources.audit_bert(p,'MOSI',pins)
 def test_missing_required_weight_rejected(self):
  p,pins=self.pins_and_bert();pins['datasets']['MOSI']['bert_files_SHA256']['missing.bin']='0'*64
  with self.assertRaises(FileNotFoundError):resources.audit_bert(p,'MOSI',pins)
 def test_two_registered_report_schemas(self):
  p=self.folder();first=p/'resources_complete.json';second=p/'resources_supplement.json'
  first.write_text(json.dumps({'datasets':{'MOSI':{'prepared_cache':'/root/cache_fixture','resolved':{'bert':'/root/bert_fixture'}}}}),encoding='utf-8')
  second.write_text(json.dumps({'datasets':{'MOSI':{'cache':{'path':'/root/cache_fixture'},'bert':{'directory':'/root/bert_fixture'}}}}),encoding='utf-8')
  pins={'datasets':{'MOSI':{'cache_suffix':'mosi_fixture','last_registered_cache':'/root/cache_fixture','last_registered_bert':'/root/bert_fixture'}}}
  for source in [first,second]:
   reports,notes=resources.resource_reports(source);cache,bert=resources.candidate_values('MOSI',pins,reports)
   self.assertTrue(any(str(x).replace('\\','/')=='/root/cache_fixture' for x in cache));self.assertTrue(any(str(x).replace('\\','/')=='/root/bert_fixture' for x in bert));self.assertEqual(notes[0]['status'],'read')
 def test_resource_pins_have_exact_accepted_splits(self):
  pins=resources.read(ROOT/'configs/resource_pins.json')
  self.assertEqual(pins['datasets']['CH_SIMSV2']['N'],{'train':2722,'valid':647})
  self.assertEqual(pins['datasets']['MOSI']['N'],{'train':1284,'valid':229})
  self.assertEqual(pins['datasets']['CH_SIMS']['N'],{'train':1368,'valid':456})
  for ds,dp in pins['datasets'].items():self.assertIn('pytorch_model.bin',dp['bert_files_SHA256']);self.assertEqual(len(dp['cache_manifest_SHA256']),64)
if __name__=='__main__':unittest.main(verbosity=2)
