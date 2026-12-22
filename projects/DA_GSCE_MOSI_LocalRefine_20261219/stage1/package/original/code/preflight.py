"""Fail-closed local/cloud resource and TRAIN/VALID input preflight."""
import os,sys,json,argparse,platform,time,importlib.util
from pathlib import Path
import numpy as np,torch
from dataio import (ROOT,DATA_SHA256,DESC_SHA256,COUNTS,resolve_path,sha256,
                    inspect_sources,prepare_data,collate_batch,read_json,write_json)

def find_descriptions(explicit=None):
 if explicit:return resolve_path(explicit,'directory'),{'mode':'explicit','requested':str(explicit)}
 candidates=[]
 for var in ['DESCRIPTIONS_DIR','DESCRIPTION_DIR','SIMS2_DESCRIPTIONS']:
  if os.environ.get(var):candidates.append(Path(os.environ[var]))
 candidates += [ROOT/'assets/descriptions',ROOT/'assets/CH_SIMSV2/descriptions',ROOT/'upload_assets/CH_SIMSV2/descriptions']
 roots=[]
 for parent in [Path('/root'),Path('/root/autodl-tmp')]:
  if parent.is_dir():
   roots += [p for p in parent.iterdir()if p.is_dir()and p.name.startswith(('DA_GSCE','RelationalGSCE','RelationalGSCD'))]
 skipped={'.venv','venv','.git','.cache','models','bert-base-chinese','bert-base-uncased','node_modules','__pycache__'}
 for root in roots:
  for base,dirs,files in os.walk(str(root)):
   depth=len(Path(base).relative_to(root).parts);dirs[:]=[d for d in dirs if d not in skipped]if depth<6 else[]
   if 'train.npz'in files:candidates.append(Path(base))
 seen=set();checked=[]
 for folder in candidates:
  s=str(folder)
  if s in seen:continue
  seen.add(s);tr=folder/'train.npz';va=folder/'valid.npz'
  if not tr.is_file()or not va.is_file():continue
  th=sha256(tr);checked.append({'directory':s,'train_SHA256':th})
  if th==DESC_SHA256['train']and sha256(va)==DESC_SHA256['valid']:
   return folder.resolve(),{'mode':'bounded registered-root search, SHA-selected','searched_roots':[str(p)for p in roots],'matching_directory':str(folder.resolve()),'checked_candidates':checked}
 raise FileNotFoundError('Required pure GA/GV bank not found. Supply --descriptions DIRECTORY containing train.npz SHA256 '+DESC_SHA256['train']+' and valid.npz SHA256 '+DESC_SHA256['valid']+'. Searched registered DA_GSCE/RelationalGSCE roots only; no download or zero-fill.')

def check_bert(value):
 p=resolve_path(value,'directory');cfg=p/'config.json';vocab=p/'vocab.txt'
 if not cfg.is_file()or not vocab.is_file():raise FileNotFoundError('Chinese BERT requires local config.json and vocab.txt: '+str(p))
 c=read_json(cfg)
 # Match transformers.models.bert.tokenization_bert.load_vocab exactly.
 # str.splitlines() also splits the LEGAL U+2028 tokens at IDs343/13502,
 # miscounting the official 21128-token vocabulary as 21130 entries.
 with vocab.open('r',encoding='utf-8') as reader:words=[line.rstrip('\n')for line in reader.readlines()]
 expected={'model_type':'bert','hidden_size':768,'num_hidden_layers':12,'num_attention_heads':12,'vocab_size':21128}
 observed={k:c.get(k,'bert'if k=='model_type'else None)for k in expected}
 observed.update(vocab_entries=len(words),max_position_embeddings=c.get('max_position_embeddings',0))
 mismatch={k:{'expected':v,'observed':observed[k]}for k,v in expected.items()if observed[k]!=v}
 if len(words)!=21128:mismatch['vocab_entries']={'expected':21128,'observed':len(words)}
 if c.get('max_position_embeddings',0)<50:mismatch['max_position_embeddings']={'expected_minimum':50,'observed':c.get('max_position_embeddings',0)}
 if mismatch:raise ValueError('Chinese BERT architecture/vocabulary mismatch: '+json.dumps(mismatch,ensure_ascii=False))
 for i,token in [(0,'[PAD]'),(100,'[UNK]'),(101,'[CLS]'),(102,'[SEP]')]:
  if words[i]!=token:raise ValueError('Chinese BERT special token identity differs')
 if not all(w in words for w in ['我','的','不']):raise ValueError('Chinese vocabulary identity unsupported')
 files=[cfg,vocab];weightfiles=[]
 for index in [p/'pytorch_model.bin.index.json',p/'model.safetensors.index.json']:
  if index.is_file():
   entries=read_json(index).get('weight_map',{});files.append(index)
   if not entries:raise ValueError('Empty BERT shard index')
   for rel in sorted(set(entries.values())):
    f=(p/rel).resolve()
    if p not in f.parents or not f.is_file():raise FileNotFoundError('BERT weight shard missing or outside directory: '+rel)
    weightfiles.append(f)
 if not weightfiles:weightfiles=[f for f in [p/'pytorch_model.bin',p/'model.safetensors']if f.is_file()]
 if not weightfiles:raise FileNotFoundError('Local BERT pretrained weight file missing; no download is permitted')
 files+=weightfiles
 return p,{'realpath':str(p),'architecture':{k:c.get(k)for k in ['model_type','hidden_size','num_hidden_layers','num_attention_heads','vocab_size','max_position_embeddings']},'files_SHA256':{str(f.relative_to(p)):sha256(f)for f in files},'BERT_weight_tensor_values_loaded':False,'pretrained_forward_QA':'not executed by data preflight; normal smoke must load and run this exact local directory','historical_BERT_pin_available':False,'vocabulary_checked_special_ids':[0,100,101,102],'vocabulary_entries':len(words),'vocabulary_parser':'file.readlines then rstrip LF; matches transformers BertTokenizer; preserves Unicode separator tokens'}

def real_data_qa(store,data,storage,splits):
 checks=[];norm=read_json(store.path/'normalization.json')
 for part in ['train','valid']:
  ds=store.dataset(part);idx=[0,1,min(7,len(ds)-1)];batch=collate_batch([ds[i]for i in range(8)])
  assert len(ds)==COUNTS[part]and batch['description'].shape==(8,2,128)
  assert torch.isfinite(batch['audio']).all()and torch.isfinite(batch['vision']).all()
  for i in idx:
   item=ds[i];s=splits[part];assert item['id']==s['id'][i];assert np.array_equal(item['text_ids'].numpy(),s['text_bert'][i,0]);assert np.array_equal(item['description'].numpy(),s['description'][i]);assert float(item['y'])==float(s['y'][i]);gaps={}
   for m in ['audio','vision']:
    row=np.nan_to_num(np.asarray(storage.values(s['source'][m])[i]),nan=0.,posinf=0.,neginf=0.);mask=np.load(store.path/part/(m+'_mask.npy'),mmap_mode='r')[i];mu=np.asarray(norm[m]['mean']);std=np.asarray(norm[m]['std']);expected=(np.clip((row-mu)/std,-12,12)*mask[:,None]).astype(np.float32);gap=float(abs(expected-item[m].numpy()).max());assert gap==0;gaps[m]=gap
   checks.append({'split':part,'row':i,'id':item['id'],'original_text_ids_exact':True,'GA_GV_and_labels_exact':True,'numeric_normalization_maxgaps':gaps})
  assert batch['audio'].shape[1]<=925 and batch['vision'].shape[1]<=232
  for m in ['audio','vision']:
   assert torch.equal(batch[m][~batch[m+'_mask']],torch.zeros_like(batch[m][~batch[m+'_mask']]))
 return {'status':'passed','real_original_records':checks,'batch_N_per_split':8,'normalization_reference':'recomputed original rows using saved TRAIN-only moments','TEST_dataset_rejected':_test_rejected(store)}
def _test_rejected(store):
 try:store.dataset('test')
 except ValueError:return True
 raise AssertionError('TEST interface unexpectedly accepted')

def main(a):
 start=time.perf_counter();report={'status':'failed','full_training_ready':False,'resolved':{},'errors':[],'warnings':[],'TEST_arrays_materialized':False,'TEST_labels_read':False,'runtime':{'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__,'CUDA_available':torch.cuda.is_available()}}
 try:
  if a.require_cuda and not torch.cuda.is_available():raise RuntimeError('CUDA required but unavailable')
  dp,search=find_descriptions(a.descriptions);report['description_resolution']=search
  data,obj,storage,splits,identity=inspect_sources(a.data,dp);report['resolved'].update(data=str(data),descriptions=str(dp),cache=str(Path(a.cache).resolve()));report['identity']=identity
  report['source_schema']={part:{'N':COUNTS[part],'fields':s['schema'],'max_token_ID':int(s['text_bert'][:,0].max()),'original_Chinese_T':True,'text_length':50,'language_audit':s['language_audit']}for part,s in splits.items()}
  bert_error=None
  try:
   bert,binfo=check_bert(a.bert);report['resolved']['bert']=str(bert);report['BERT']=binfo
   if max(int(s['text_bert'][:,0].max())for s in splits.values())>=21128:raise ValueError('Dataset token ID outside pinned Chinese vocabulary')
  except (FileNotFoundError,ValueError)as e:
   bert_error=str(e);report['resolved']['bert']=None
   if not a.data_qa_only:raise
   report['warnings'].append('Data-only QA; pretrained BERT has NOT been checked: '+bert_error)
  if a.prepare:
   store=prepare_data(data,dp,a.cache);report['prepared_cache']=str(store.path);report['mask_audit']=store.manifest['mask_audit'];report['real_data_QA']=real_data_qa(store,data,storage,splits)
  report['full_training_ready']=bert_error is None;report['status']='ready'if report['full_training_ready']else'data_QA_passed_BERT_unverified';report['scope']='TRAIN2722/VALID647 only; no TEST constructor or TEST value access; pretrained forward remains normal smoke responsibility'
 except Exception as e:
  report['errors'].append(type(e).__name__+': '+str(e))
 report['seconds']=time.perf_counter()-start;write_json(a.out,report);print(json.dumps(report,ensure_ascii=False),flush=True)
 return 0 if not report['errors']else 1
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--data',default=os.environ.get('SIMS2_PKL','autodl-fs/MMSA/DMD/dataset/SIMSV2/unaligned.pkl'));p.add_argument('--bert',default=os.environ.get('BERT_DIR','/root/autodl-fs/MMSA/bert-base-chinese'));p.add_argument('--descriptions',default=os.environ.get('DESCRIPTIONS_DIR'));p.add_argument('--cache',default=str(ROOT/'.cache/data'));p.add_argument('--out',default=str(ROOT/'outputs/preflight.json'));p.add_argument('--prepare',action='store_true');p.add_argument('--require-cuda',action='store_true');p.add_argument('--data-qa-only',action='store_true');args=p.parse_args();sys.exit(main(args))


