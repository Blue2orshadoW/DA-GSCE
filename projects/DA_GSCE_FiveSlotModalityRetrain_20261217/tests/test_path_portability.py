"""Path identity regression: no training and no research predictions."""
import contextlib,hashlib,json,sys,tempfile,unittest
from pathlib import Path,PurePosixPath
from unittest import mock
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code'))
import workflow,data_cache
from profiles import get_profile
import torch

QA=ROOT/'QA'/'PATH_PORTABILITY_ONLY'

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,obj):
 p.parent.mkdir(parents=True,exist_ok=True)
 p.write_text(json.dumps(obj,indent=2)+'\n',encoding='utf-8')

class PathPortability(unittest.TestCase):
 def setUp(self):
  QA.mkdir(parents=True,exist_ok=True)
  self.tmp=tempfile.TemporaryDirectory(prefix='synthetic_',dir=str(QA))
  self.root=Path(self.tmp.name)
 def tearDown(self):self.tmp.cleanup()
 def fake_source(self,backslash=True):
  for n in ['train.py','common.py','modality_model.py','data_cache.py']:
   p=self.root/'code'/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('# synthetic QA\n',encoding='utf-8')
  p=self.root/'original'/'code'/'model.py';p.parent.mkdir(parents=True,exist_ok=True);p.write_text('# immutable model\n',encoding='utf-8')
  rel=r'code\model.py' if backslash else 'code/model.py'
  write(self.root/'configs/original_code_SHA256.json',{rel:digest(p)})
  return p
 def test_01_actual_source_registry_is_posix_and_hash_exact(self):
  pins=json.loads((ROOT/'configs/original_code_SHA256.json').read_text(encoding='utf-8'))
  self.assertGreater(len(pins),20)
  for rel,h in pins.items():
   self.assertNotIn('\\',rel)
   self.assertFalse(PurePosixPath(rel).is_absolute())
   self.assertNotIn('..',PurePosixPath(rel).parts)
   self.assertEqual(digest(ROOT/'original'/rel),h,rel)
 def test_02_windows_pin_keys_produce_canonical_records(self):
  p=self.fake_source(True)
  with mock.patch.object(workflow,'ROOT',self.root):records=workflow.training_code()
  self.assertEqual(records['original/code/model.py'],digest(p))
  self.assertFalse(any('\\'in k for k in records))
  self.assertEqual(PurePosixPath(r'code\model.py'.replace('\\','/')).parts,('code','model.py'))
 def test_03_normalized_key_does_not_disable_digest_verification(self):
  p=self.fake_source(True);p.write_text('# CHANGED immutable model\n',encoding='utf-8')
  with mock.patch.object(workflow,'ROOT',self.root):
   with self.assertRaisesRegex(RuntimeError,'Pinned original code changed'):workflow.training_code()
 def test_04_slash_and_backslash_pin_spellings_map_to_same_sources(self):
  self.fake_source(True)
  with mock.patch.object(workflow,'ROOT',self.root):a=workflow.training_code()
  self.fake_source(False)
  with mock.patch.object(workflow,'ROOT',self.root):b=workflow.training_code()
  self.assertEqual({k:v for k,v in a.items()if k.startswith('original/')},{k:v for k,v in b.items()if k.startswith('original/')})
 def cache_fixture(self,wrong_digest=False):
  prof=get_profile('CH_SIMS');cache=self.root/'cache';source=self.root/'original/code/profile_data.py'
  source.parent.mkdir(parents=True,exist_ok=True);source.write_text('# synthetic immutable preprocessing\n',encoding='utf-8')
  f=cache/'train/tokens.npy';f.parent.mkdir(parents=True,exist_ok=True);f.write_bytes(b'SYNTHETIC HASH PATH ONLY')
  m=dict(schema='CompleteModel_full_raw_TRAIN_VALID_v1',status='complete',identity=dict(data_SHA256=prof['raw_SHA256'],banks={s:dict(SHA256=prof['description_SHA256'][s])for s in ['train','valid']}),preprocessing_code_SHA256={r'code\profile_data.py':digest(source)},cache_files_SHA256={r'train\tokens.npy':('0'*64 if wrong_digest else digest(f))},TEST_arrays_materialized=False,TEST_labels_read=False,GR_used=False)
  write(cache/'manifest.json',m)
  class HashOnlyDataset:
   def __init__(self,folder,split,dataset):self.n=prof['TRAIN_N'if split=='train'else'VALID_N']
   def __len__(self):return self.n
   def __getitem__(self,i):return dict(description=torch.zeros(2,128),audio=torch.zeros(2,3),vision=torch.zeros(2,3),y=torch.tensor(0.))
  return cache,HashOnlyDataset
 def test_05_cached_manifest_paths_accept_windows_separators(self):
  cache,cls=self.cache_fixture()
  with mock.patch.object(data_cache,'ROOT',self.root),mock.patch.object(data_cache,'CachedDataset',cls):a=data_cache.audit_cache(cache,'CH_SIMS',True)
  self.assertTrue(a['all_input_files_SHA_checked']);self.assertEqual(a['N'],dict(train=1368,valid=456))
 def test_06_cached_manifest_digest_still_rejects_changed_bytes(self):
  cache,cls=self.cache_fixture(True)
  with mock.patch.object(data_cache,'ROOT',self.root),mock.patch.object(data_cache,'CachedDataset',cls):
   with self.assertRaisesRegex(ValueError,'Cached input changed'):data_cache.audit_cache(cache,'CH_SIMS',True)

if __name__=='__main__':
 result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(PathPortability))
 report=dict(status='passed'if result.wasSuccessful()else'failed',tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),scope='OS-independent relative path/digest regression only; temporary synthetic file identities, no training',python=sys.version.split()[0],source_SHA256={name:digest(ROOT/'code'/name)for name in ['workflow.py','train.py','data_cache.py']},actual_original_registry_SHA256=digest(ROOT/'configs/original_code_SHA256.json'),Windows_pins_simulated=True,POSIX_path_parts_checked=True,hash_rejection_preserved=True,TEST_used=False)
 write(ROOT/'QA/PATH_PORTABILITY_QA.json',report)
 print(json.dumps(report,ensure_ascii=False))
 raise SystemExit(0 if result.wasSuccessful()else 1)
