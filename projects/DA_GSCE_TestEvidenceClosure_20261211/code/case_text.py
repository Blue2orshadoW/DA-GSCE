"""Exact prepared TEST case text; optional, never used as a model input.
Only named TEST strings and cue-token fields are accessed. No label values,
original numeric A/V arrays, tokenizer, BERT, or model weights are loaded.
The caller must already expose the accepted FinalTest original/code modules.
"""
import collections,copy,hashlib,os
from pathlib import Path
import numpy as np

NAMES={'CH_SIMS':'sims_unaligned_39_reason.pkl','CH_SIMSV2':'sims2_unaligned_50_reason.pkl','MOSI':'mosi_unaligned_50_reason.pkl'}
TEXT_FIELDS=('raw_text','raw_text_en','audio_clue','visual_clue')
TOKEN_FIELDS=('audio_clue_bert','visual_clue_bert')
ALLOWED=('id',)+TEXT_FIELDS+TOKEN_FIELDS
ALIASES={'sims':'CH_SIMS','sims2':'CH_SIMSV2','mosi':'MOSI','CH-SIMS':'CH_SIMS','CH-SIMSV2':'CH_SIMSV2'}

def _file_sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb')as f:
  for x in iter(lambda:f.read(4*1024*1024),b''):h.update(x)
 return h.hexdigest()
def _variants(value):
 s=str(value).replace('\\','/');result=[Path(value)]
 for prefix in ('/root/autodl-fs/','/autodl-fs/data/','/autodl-fs/'):
  if s.startswith(prefix):
   tail=s[len(prefix):];result += [Path(x)/tail for x in ('/root/autodl-fs','/autodl-fs/data','/autodl-fs')];break
 return result

class CaseText:
 def __init__(self,dataset,final_assets_record,final_test_root,prepared_override=None):
  self._start(dataset,final_assets_record,final_test_root)
  if self.dataset not in NAMES:
   self._error='Unsupported dataset';return
  expected=self._source['expected_prepared_SHA256']
  if not isinstance(expected,str)or len(expected)!=64:
   self._error='Missing frozen prepared_SHA256';return
  failures=[]
  for path in self._candidates(prepared_override):
   try:
    if not path.is_file():continue
    actual=_file_sha(path)
    if actual!=expected:
     failures.append(dict(path=str(path),reason='prepared_SHA256_mismatch',actual_SHA256=actual));continue
    self._source.update(prepared=str(path.resolve()),prepared_SHA256=actual,registered_SHA_matches=True)
    from dataio import load_metadata
    obj,storage=load_metadata(path)
    if 'test'not in obj or not isinstance(obj['test'],dict):raise ValueError('Prepared has no test dictionary')
    self._ingest(obj['test'],storage)
    del obj
    self._ready=True;self._error=None;self._source['status']='available';break
   except Exception as e:
    failures.append(dict(path=str(path),reason='prepared_text_contract_unreadable',error=type(e).__name__+': '+str(e)))
  self._source['candidate_failures']=failures
  if not self._ready:
   self._error='Registered prepared text unavailable; no substitute text was used'

 def _start(self,dataset,record,final_root):
  self.dataset=ALIASES.get(str(dataset),str(dataset));self._ready=False;self._error='Prepared not yet loaded';self._mapping={};self._arrays={};self._tokens={};self._token_arrays={};self._storage=None
  expected=record.get('prepared_SHA256')if hasattr(record,'get')else getattr(record,'prepared_SHA256',None)
  field=lambda key:record.get(key)if hasattr(record,'get')else getattr(record,key,None)
  self._root=Path(final_root);self._source=dict(encoding_checkpoint_SHA256=field('encoding_checkpoint_SHA256'),encoding_reference_SHA256=field('encoding_reference_SHA256'),description_bank_SHA256=field('TEST_bank_SHA256'),status='unavailable',dataset=self.dataset,split='test',expected_prepared_SHA256=expected,prepared=None,prepared_SHA256=None,registered_SHA_matches=False,fields_materialized=[],TEST_label_values_materialized=False,model_or_weights_loaded=False,generation_condition='unknown; audio/visual names do not establish single-modality generation',generated_text_truth_verified=False,word_level_alignment='unresolved_no_reencoding',visible_policy='first50 physical prepared tokens, as the registered independent TEXT cue encoding',synthetic_QA=False)

 def _candidates(self,override):
  name=NAMES[self.dataset];envname={'CH_SIMS':'SIMS_PREPARED_PKL','CH_SIMSV2':'SIMS2_PREPARED_PKL','MOSI':'MOSI_PREPARED_PKL'}[self.dataset]
  values=[]
  if override:values.append(override)
  for key in ('CLOSURE_PREPARED_'+self.dataset,envname):
   if os.environ.get(key):values.append(os.environ[key])
  values += [Path(x)/name for x in ('/root/autodl-fs/MMSA/TEXT-main/TEXT-main/datasets','/autodl-fs/data/MMSA/TEXT-main/TEXT-main/datasets','/root/autodl-tmp')]
  values += [self._root/'assets'/self.dataset/name,self._root/'data'/name]
  result=[];seen=set()
  for value in values:
   for p in _variants(value):
    if str(p)not in seen:seen.add(str(p));result.append(p)
  self._source['candidate_paths']=[str(p)for p in result]
  return result

 def _ingest(self,split,storage):
  def take(name):
   if name not in ALLOWED:raise AssertionError('Unapproved prepared field')
   self._source['fields_materialized'].append('test/'+name)
   return storage.values(split[name])
  if 'id'not in split:raise KeyError('Prepared test lacks id')
  raw_ids=np.asarray(take('id'))
  if raw_ids.ndim<1:raise ValueError('Prepared test IDs are not a row array')
  ids=[str(v)if np.asarray(v).ndim==0 else'$_$'.join(map(str,v))for v in raw_ids]
  self._mapping=collections.defaultdict(list)
  for i,sid in enumerate(ids):self._mapping[sid].append(i)
  self._N=len(ids);self._storage=storage
  for field in TEXT_FIELDS:
   if field in split:
    array=np.asarray(take(field));self._arrays[field]=array if array.shape==(len(ids),)else None
  # Retain only approved token proxies. Values are requested lazily per field,
  # never by traversing the complete TEST dictionary or any target field.
  self._tokens={k:split[k]for k in TOKEN_FIELDS if k in split}

 @property
 def status(self):
  result=copy.deepcopy(self._source);result.update(status='available'if self._ready else'unavailable',reason=self._error,N=getattr(self,'_N',None));return result

 def _visibility(self,field,index):
  if field not in TOKEN_FIELDS:raise AssertionError('Not a cue token field')
  base=dict(status='unavailable',field='test/'+field,physical_prefix_limit=50,word_level_alignment='unresolved_no_reencoding',source_checkpoint_token_match='not_reencoded_in_text_attachment')
  if field not in self._tokens:return dict(base,reason='Field absent in prepared')
  try:
   if field not in self._token_arrays:
    self._token_arrays[field]=self._storage.values(self._tokens[field]);self._source['fields_materialized'].append('test/'+field)
   token=np.asarray(self._token_arrays[field][index])
   if token.ndim!=2 or token.shape[0]!=3:raise ValueError('Token row must have shape [3,L]')
   if not np.isfinite(token).all()or not np.array_equal(token,np.floor(token)):raise ValueError('Nonintegral or nonfinite token triplet')
   token=token.astype('<i8');ids=token[0];mask=token[1]
   if not np.isin(mask,[0,1]).all():raise ValueError('Nonbinary attention mask')
   mask=mask>0;content=mask&~np.isin(ids,[0,101,102]);prefix=token[:,:50]
   return dict(base,status='available',storage_width=int(token.shape[1]),prefix_attention_tokens=int(mask[:50].sum()),attention_tokens_after_prefix=int(mask[50:].sum()),content_tokens_after_prefix=int(content[50:].sum()),content_truncated=bool(content[50:].any()),visible_content_available=bool(content[:50].any()),visible_triplet_shape=list(prefix.shape),visible_triplet_dtype='<i8',visible_triplet_SHA256=hashlib.sha256(prefix.tobytes(order='C')).hexdigest(),full_string_is_not_asserted_fully_encoded=True)
  except Exception as e:return dict(base,reason=type(e).__name__+': '+str(e))

 def get(self,sid):
  sid=str(sid);result=dict(status='unavailable',id=sid,dataset=self.dataset,fields={},source_identity=self.status,generated_statements_are_verified_facts=False)
  if not self._ready:return dict(result,reason=self._error)
  indices=self._mapping.get(sid,[])
  if len(indices)!=1:return dict(result,reason='TEST ID missing or nonunique; matched_rows='+str(len(indices)))
  i=indices[0];result.update(prepared_test_row=int(i),id_match='exact_unique');problems=[]
  try:
   for field in TEXT_FIELDS:
    array=self._arrays.get(field);value=array[i]if array is not None else None
    role='generator_output_not_verified_observation'if field in ('audio_clue','visual_clue')else('prepared_translation'if field=='raw_text_en'else'original_prepared_text_field')
    if isinstance(value,str)and value.strip():
     item=dict(status='available',text=value,string_SHA256=hashlib.sha256(value.encode('utf8')).hexdigest(),field='test/'+field,text_role=role)
     if field in ('audio_clue','visual_clue'):item['visibility']=self._visibility(field+'_bert',i)
     result['fields'][field]=item
    else:
     result['fields'][field]=dict(status='unavailable',field='test/'+field,reason='Missing, empty, nonscalar or nonstring field; no fallback used',text_role=role)
     if field!='raw_text_en':problems.append(field)
   result['status']='available'if not problems else'unavailable';result['reason']=None if not problems else'Missing required original text/cue fields: '+','.join(problems);result['source_identity']=self.status
   return result
  except Exception as e:return dict(result,status='unavailable',reason='Prepared row attachment failed: '+type(e).__name__+': '+str(e))

def self_test():
 """In-memory fixtures only. No raw/prepared files, labels or weights opened."""
 class LabelBomb:
  def __array__(self,*args,**kwargs):raise AssertionError('Label accessed')
 class Storage:
  @staticmethod
  def values(value):
   if isinstance(value,LabelBomb):raise AssertionError('Label proxy materialized')
   return np.asarray(value)
 n=2;tok=np.zeros((n,3,60),np.int64);tok[:,0,0]=101;tok[:,0,1:59]=9;tok[:,0,59]=102;tok[:,1,:]=1
 split=dict(id=np.asarray(['Q1','Q2']),raw_text=np.asarray(['literal one','literal two']),raw_text_en=np.asarray(['translation one','translation two']),audio_clue=np.asarray(['generated audio one','generated audio two']),visual_clue=np.asarray(['generated visual one','generated visual two']),audio_clue_bert=tok,visual_clue_bert=tok[:,:,:20],regression_labels=LabelBomb())
 x=CaseText.__new__(CaseText);x._start('CH_SIMSV2',{'prepared_SHA256':'f'*64},Path('SYNTHETIC_NO_IO'));x._ingest(split,Storage);x._ready=True;x._error=None;x._source.update(status='available',synthetic_QA=True)
 q=x.get('Q1');assert q['status']=='available'and q['fields']['raw_text']['text']=='literal one';assert q['fields']['audio_clue']['visibility']['content_truncated']is True;assert q['fields']['audio_clue']['visibility']['content_tokens_after_prefix']==9;assert q['fields']['visual_clue']['visibility']['content_truncated']is False;assert not any('label'in k for k in x.status['fields_materialized']);assert x.get('NO_SUCH_ID')['status']=='unavailable'
 split['id']=np.asarray(['Q1','Q1']);y=CaseText.__new__(CaseText);y._start('CH_SIMS',{'prepared_SHA256':'f'*64},Path('SYNTHETIC_NO_IO'));y._ingest(split,Storage);y._ready=True;assert y.get('Q1')['status']=='unavailable'
 class NoCandidate(CaseText):
  def _candidates(self,override):return []
 z=NoCandidate('MOSI',{'prepared_SHA256':'f'*64},Path('SYNTHETIC_NO_IO'));assert z.status['status']=='unavailable'and z.get('Q1')['status']=='unavailable'
 from unittest import mock
 class WrongSHA(CaseText):
  def _candidates(self,override):return [Path('SYNTHETIC_HASH_MISMATCH_NO_IO')]
 with mock.patch('pathlib.Path.is_file',return_value=True),mock.patch(__name__+'._file_sha',return_value='0'*64):
  bad=WrongSHA('MOSI',{'prepared_SHA256':'f'*64},Path('SYNTHETIC_NO_IO'));assert bad.status['status']=='unavailable'and bad.status['candidate_failures'][0]['reason']=='prepared_SHA256_mismatch'
 return dict(SHA_mismatch_nonblocking=True,status='passed',scope='in-memory synthetic fixtures only',no_files_opened=True,labels_accessed=False,models_loaded=False,duplicate_missing_ID_handled=True,string_identity_preserved=True,first50_physical_visibility_checked=True,missing_resource_nonblocking=True)

if __name__=='__main__':
 import argparse,json
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--self-test',action='store_true');a=p.parse_args()
 if a.self_test:print(json.dumps(self_test()))
 else:p.print_help()