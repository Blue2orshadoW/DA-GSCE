"""Optional VALID-only case text attachment. No labels, model or training.

Generated strings are shown as generator outputs, never verified physical facts.
Even a registered prepared SHA does not establish word-level embedding/attribution
alignment: no token re-encoding or truncation audit is performed here.
"""
import argparse,collections,hashlib,importlib.util,json,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
PINNED={
 'CH_SIMS':{'name':'sims_unaligned_39_reason.pkl','sha':'2c2ad6b4a13b7017209899b9021f488997a9dda71f90ea1e46169919de7951d5'},
 'CH_SIMSV2':{'name':'sims2_unaligned_50_reason.pkl','sha':'d81c7f0a429c179cf1ed8bfd5f20da5646085753138fbdccfce3d42a1a0dd681'},
 'MOSI':{'name':'mosi_unaligned_50_reason.pkl','sha':'168ca74ff1bab715bc7863757bcee18d7152b7f6e2fcd8a3ee9a551cfb325b18'}}
FIELDS=('audio_clue','visual_clue','raw_text','raw_text_en')

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb')as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def read_jsonl(path):
 rows=[]
 with Path(path).open('r',encoding='utf-8-sig')as f:
  for i,line in enumerate(f,1):
   if line.strip():
    v=json.loads(line)
    if not isinstance(v,dict):raise ValueError('Case JSONL row must be an object, line '+str(i))
    rows.append(v)
 return rows
def case_id(row):
 direct=row.get('id');nested=row.get('metadata',{}).get('id')if isinstance(row.get('metadata'),dict)else None
 if direct is not None and nested is not None and str(direct)!=str(nested):return None
 return str(direct if direct is not None else nested)if direct is not None or nested is not None else None
def infer_dataset(rows,path,explicit=None):
 if explicit:return explicit
 present={str(r['dataset'])for r in rows if r.get('dataset')is not None}
 if len(present)==1 and next(iter(present))in PINNED:return next(iter(present))
 low=str(path).lower()
 for ds,marks in [('CH_SIMSV2',['ch_simsv2','simsv2','sims2']),('CH_SIMS',['ch_sims','ch-sims','/sims/']),('MOSI',['/mosi/','\\mosi\\','_mosi_'])]:
  if any(m in low for m in marks):return ds
 return None

def resolve_prepared(dataset,explicit=None):
 from dataio import resolve_path
 if explicit:
  try:return resolve_path(explicit),[str(explicit)]
  except FileNotFoundError:return None,[str(explicit)]
 if dataset not in PINNED:return None,[]
 name=PINNED[dataset]['name'];prefixes=['/root/autodl-fs/MMSA/TEXT-main/TEXT-main/datasets','/autodl-fs/data/MMSA/TEXT-main/TEXT-main/datasets','/root/autodl-tmp']
 envname={'CH_SIMS':'SIMS_PREPARED_PKL','CH_SIMSV2':'SIMS2_PREPARED_PKL','MOSI':'MOSI_PREPARED_PKL'}[dataset]
 candidates=([os.environ[envname]]if os.environ.get(envname)else[])+[str(Path(p)/name)for p in prefixes]
 for value in candidates:
  try:return resolve_path(value),candidates
  except FileNotFoundError:pass
 return None,candidates

def load_valid_text(path):
 """Only these named VALID fields are materialized; target fields are untouched."""
 from dataio import load_metadata
 import numpy as np
 obj,storage=load_metadata(path)
 if'valid'not in obj or not isinstance(obj['valid'],dict):raise ValueError('Prepared lacks valid dictionary')
 valid=obj['valid']
 if'id'not in valid:raise KeyError('Prepared valid lacks id')
 touched=[]
 def values(name):
  if name not in('id',)+FIELDS:raise AssertionError('Unapproved field access')
  touched.append('valid/'+name);return storage.values(valid[name])
 ids=np.asarray(values('id'))
 canonical=[str(v)if np.asarray(v).ndim==0 else'$_$'.join(map(str,v))for v in ids]
 mapping=collections.defaultdict(list)
 for i,s in enumerate(canonical):mapping[s].append(i)
 arrays={}
 for field in FIELDS:
  if field in valid:
   x=np.asarray(values(field))
   arrays[field]=x if x.shape==(len(canonical),)else None
 return mapping,arrays,touched

def attach_rows(rows,prepared,dataset,expected_sha=None,synthetic_QA=False):
 expected=expected_sha if expected_sha is not None else PINNED.get(dataset,{}).get('sha');provenance={'prepared':str(prepared)if prepared else None,'dataset':dataset,'registered_expected_prepared_SHA256':expected,'split':'valid','labels_accessed':False,'TRAIN_arrays_materialized':False,'TEST_arrays_materialized':False,'generation_condition':'unknown; audio/visual field names do not prove generator observed only one modality','semantic_truth_verified':False,'embedding_text_token_alignment':'unresolved: no token/encoder/truncation verification in this attachment','word_level_attribution_supported':False,'synthetic_QA':bool(synthetic_QA)}
 arrays={};mapping={};error=None
 if prepared is None:error='Prepared unavailable; existing case raw_text and unit/position metadata retained'
 else:
  provenance['prepared_realpath']=str(Path(prepared).resolve());provenance['prepared_SHA256']=sha(prepared);provenance['registered_prepared_SHA_matches']=expected is not None and provenance['prepared_SHA256']==expected
  try:mapping,arrays,touched=load_valid_text(prepared);provenance['fields_materialized']=touched
  except Exception as e:error='Prepared text contract unreadable: '+type(e).__name__+': '+str(e)
 out=[]
 for original in rows:
  row=dict(original);sid=case_id(original);reasons=[];item={'id':sid,'source_identity':provenance,'existing_case_raw_text':original.get('raw_text'),'generated_text_is_verified_fact':False,'token_truncation_or_word_attribution_verified':False}
  if error:status='unavailable';reasons.append(error)
  elif sid is None:status='unresolved';reasons.append('Case ID absent or conflicting')
  elif len(mapping.get(sid,[]))!=1:status='unresolved';reasons.append('VALID ID missing or nonunique: matched_rows='+str(len(mapping.get(sid,[]))))
  else:
   index=mapping[sid][0];item['prepared_valid_row']=index;item['id_match']='exact_unique';status='available'
   if not provenance['registered_prepared_SHA_matches']:status='unresolved';reasons.append('Prepared version not matched to registered encoder source SHA')
   for field in FIELDS:
    array=arrays.get(field);value=array[index]if array is not None else None
    if isinstance(value,str):
     item[field]={'text':value,'field':'valid/'+field,'text_role':'generator_output_not_verified_observation'if field.endswith('_clue')else'original_prepared_text_field','string_SHA256':hashlib.sha256(value.encode('utf8')).hexdigest()}
     if field.endswith('_clue')and not value.strip():status='unresolved';reasons.append('Empty generated text field valid/'+field)
    elif field in('audio_clue','visual_clue'):status='unresolved';reasons.append('Missing or nonscalar-string field valid/'+field+'; no residual/summary fallback used')
   if'raw_text'in item and original.get('raw_text')is not None:item['prepared_raw_text_literal_matches_case']=item['raw_text']['text']==str(original['raw_text'])
  item['reasons']=reasons;row['case_text_status']=status;row['case_text']=item;out.append(row)
 return out,provenance

def run(cases,prepared,out,dataset=None):
 cases=Path(cases).resolve();rows=read_jsonl(cases);dataset=infer_dataset(rows,cases,dataset);source,attempts=resolve_prepared(dataset,prepared);attached,provenance=attach_rows(rows,source,dataset);target=Path(out)
 if target.suffix.lower()!='.jsonl':target=target/'cases_with_text.jsonl'
 target=target.resolve()
 if target==cases:raise ValueError('Attachment must not overwrite original case JSONL')
 if target.exists():raise FileExistsError('Preserve existing attached output; choose a new --out')
 target.parent.mkdir(parents=True,exist_ok=True)
 with target.open('w',encoding='utf8',newline='\n')as f:
  for row in attached:f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
 summary={'status':'attachment_completed_optional','source_cases':str(cases),'source_cases_SHA256':sha(cases),'output':str(target),'output_SHA256':sha(target),'case_count':len(rows),'case_text_status_counts':dict(collections.Counter(r['case_text_status']for r in attached)),'prepared_candidate_paths':attempts,'source_identity':provenance,'numeric_case_fields_changed':False,'labels_read':False,'model_or_training_executed':False,'TEST_used':False}
 target.with_suffix('.manifest.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf8');print(json.dumps(summary,ensure_ascii=False),flush=True);return summary

def self_test():
 import pickle,numpy as np,time
 folder=ROOT/'QA'/'attach_case_text'/time.strftime('%Y%m%d_%H%M%S');folder.mkdir(parents=True,exist_ok=False);prepared=folder/'SYNTHETIC_prepared.pkl'
 obj={'train':{'id':np.asarray(['NOT_READ_TRAIN']),'regression_labels':np.asarray([999999.])},'valid':{'id':np.asarray(['QA1','QA2']),'audio_clue':np.asarray(['SYNTHETIC: fast speech','SYNTHETIC: soft voice']),'visual_clue':np.asarray(['SYNTHETIC: raised hands','SYNTHETIC: still posture']),'raw_text':np.asarray(['SYNTHETIC text1','SYNTHETIC text2']),'raw_text_en':np.asarray(['SYNTHETIC translation1','SYNTHETIC translation2']),'regression_labels':np.asarray([123456.,-123456.])},'test':{'id':np.asarray(['NOT_READ_TEST']),'regression_labels':np.asarray([888888.])}}
 with prepared.open('wb')as f:pickle.dump(obj,f,protocol=4)
 cases=[{'id':'QA1','raw_text':'SYNTHETIC text1','prediction_native':.25,'unit_registry':[{'id':'GA'}]},{'id':'QA2','prediction_native':-.5},{'id':'MISSING','prediction_native':.7}]
 original=json.dumps(cases,sort_keys=True);rows,prov=attach_rows(cases,prepared,None,expected_sha=sha(prepared),synthetic_QA=True)
 assert rows[0]['case_text_status']=='available'and rows[1]['case_text_status']=='available'and rows[2]['case_text_status']=='unresolved';assert json.dumps(cases,sort_keys=True)==original
 assert all('regression_labels'not in s and s.startswith('valid/')for s in prov['fields_materialized']);assert rows[0]['case_text']['audio_clue']['text']==obj['valid']['audio_clue'][0]
 unavailable,_=attach_rows(cases,None,None,synthetic_QA=True);assert all(r['case_text_status']=='unavailable'for r in unavailable)
 bad,_=attach_rows(cases,prepared,'CH_SIMSV2',synthetic_QA=True);assert bad[0]['case_text_status']=='unresolved'
 obj['valid']['id']=np.asarray(['QA1','QA1']);duplicate=folder/'SYNTHETIC_duplicate.pkl'
 with duplicate.open('wb')as f:pickle.dump(obj,f,protocol=4)
 dupe,_=attach_rows(cases,duplicate,None,expected_sha=sha(duplicate),synthetic_QA=True);assert dupe[0]['case_text_status']=='unresolved'
 obj['valid']['id']=np.asarray(['QA1','QA2']);obj['valid']['audio_clue']=np.zeros((2,3,50));numeric=folder/'SYNTHETIC_numeric_not_text.pkl'
 with numeric.open('wb')as f:pickle.dump(obj,f,protocol=4)
 num,_=attach_rows(cases,numeric,None,expected_sha=sha(numeric),synthetic_QA=True);assert num[0]['case_text_status']=='unresolved'and'audio_clue'not in num[0]['case_text']
 report={'status':'passed','scope':'SYNTHETIC fixture interface QA only; not real commentary or model results','matched_unique_ID_text':True,'missing_prepared_retains_cases':True,'missing_duplicate_ID_unresolved':True,'numeric_tokens_never_guessed_as_strings':True,'registered_version_mismatch_unresolved':True,'original_numeric_fields_preserved':True,'labels_accessed':False,'TRAIN_TEST_arrays_materialized':False,'fields_materialized':prov['fields_materialized'],'actual_prepared_file_available_locally':False}
 (folder/'QA_RESULT.json').write_text(json.dumps(report,indent=2),encoding='utf8');print('SYNTHETIC_ATTACHMENT_QA_PASSED '+str(folder/'QA_RESULT.json'));return report
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cases');p.add_argument('--prepared');p.add_argument('--out');p.add_argument('--dataset',choices=list(PINNED));p.add_argument('--self-test',action='store_true');a=p.parse_args()
 if a.self_test:self_test()
 else:
  if not a.cases or not a.out:p.error('--cases and --out required unless --self-test')
  run(a.cases,a.prepared,a.out,a.dataset)
