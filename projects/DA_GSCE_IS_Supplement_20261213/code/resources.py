"""Strict local asset discovery; no downloads or TEST materialization."""
import argparse,os,sys,json,shutil
from pathlib import Path
from common import ROOT,read,write,sha,runtime,event
from profiles import PROFILES,get_profile
from data_cache import audit_cache

def candidate_cache(ds):
 p=get_profile(ds);suffix={'CH_SIMS':'ch_sims_c9e20c13ec04_fullseq_v1','CH_SIMSV2':'simsv2_c5327d86ff15_fullseq_v2','MOSI':'mosi_78e0f8b5ef8f_fullseq_v1'}[ds]
 explicit=os.environ.get(ds+'_CACHE');c=[]
 if explicit:c.append(Path(explicit))
 for s in [os.environ.get('TRAINVALID_ROOT'),'/root/autodl-tmp/DA_GSCE_CompleteModel_20261210_storage/trainvalid','/root/DA_GSCE_ChineseFrontend_20261209/.cache/trainvalid']:
  if s:c.append(Path(s)/suffix)
 old=Path(os.environ.get('COMPLETE_MODEL_ROOT','/root/DA_GSCE_CompleteModel_20261210'))
 rf=old/'outputs/resources.json'
 if rf.is_file():
  try:
   v=read(rf)['datasets'][ds];c.append(Path(v['prepared_cache']))
  except (KeyError,TypeError):pass
 return c

def bert_candidates(ds):
 if ds=='MOSI':
  c=[os.environ.get('BERT_ENGLISH_DIR'),'/root/autodl-tmp/TEXT_AutoDL_torch190_code_20261123/.cache/bert_compat/42a6c753381ba74055f7','/root/autodl-tmp/bert-base-uncased-official','/root/autodl-fs/MMSA/bert-base-uncased','/autodl-fs/data/MMSA/bert-base-uncased']
 else:c=[os.environ.get('BERT_CHINESE_DIR'),'/root/autodl-fs/MMSA/bert-base-chinese','/autodl-fs/data/MMSA/bert-base-chinese']
 return [Path(v) for v in c if v]

def bert_check(folder,ds):
 p=Path(folder).resolve();expected=read(ROOT/'reference'/ds/'seed_2026/protocol.json')['pretrained_bert_files_SHA256']
 for name,h in expected.items():
  if not(p/name).is_file() or sha(p/name)!=h:raise ValueError('Pinned pretrained BERT file absent/different: '+name)
 # Original loader selects safetensors automatically when installed; do not silently change it.
 if (p/'model.safetensors').is_file():raise ValueError('Use the historical bin-only compatibility directory; do not mix new safetensors with this pinned loader')
 return {'directory':str(p),'files_SHA256':expected,'actual_pretrained_forward_pending_smoke':True}

def cp_candidates(ds,seed,registration):
 e=os.environ.get('BASELINE_'+ds+'_'+str(seed));v=[Path(e)] if e else []
 v.append(Path(registration['original_cloud_run_dir'])/'best.pt')
 for root in [Path(os.environ.get('COMPLETE_MODEL_ROOT','/root/DA_GSCE_CompleteModel_20261210'))/'outputs',Path('/root/autodl-tmp/DA_GSCE_CompleteModel_20261210_storage/outputs')]:
  v.append(root/'matrix'/ds/'default/plain_concat'/('seed_'+str(seed))/'best.pt')
 return v

def main(a):
 rt=runtime();errors=[];resources={};reg=read(ROOT/'configs/baseline_registry.json')
 if sys.version_info[:2]!=(3,8):errors.append('Formal runtime requires the existing Python3.8 environment')
 if not rt['torch'].startswith('1.9.0'):errors.append('Formal runtime requires existing Torch1.9.0; no upgrade is performed')
 import transformers
 if transformers.__version__!='4.30.2':errors.append('Use the existing Transformers4.30.2 environment; no automatic upgrade')
 if not rt['CUDA']:errors.append('CUDA unavailable; local synthetic QA is separate')
 if len(a.gpus)>__import__('torch').cuda.device_count():errors.append('Fewer GPUs than configured lanes')
 out=Path(a.output).resolve();out.mkdir(parents=True,exist_ok=True);free=shutil.disk_usage(out).free/2**30
 if free<2.:errors.append('Actual output mount has less than2GiB free')
 for ds in a.datasets:
  r={'errors':[]};resources[ds]=r;event('dataset_resource_check_started',dataset=ds)
  for p in candidate_cache(ds):
   if (p/'manifest.json').is_file():
    try:
     event('cache_SHA_check_started',dataset=ds,path=str(p));r['cache']=audit_cache(p,ds,True);event('cache_SHA_check_passed',dataset=ds,path=str(p));break
    except Exception as e:r['errors'].append('cache '+str(p)+': '+str(e))
  if 'cache' not in r:r['errors'].append('Missing accepted '+ds+' full TRAIN/VALID cache; candidates='+repr([str(p) for p in candidate_cache(ds)]))
  for p in bert_candidates(ds):
   if p.is_dir():
    try:
     event('BERT_SHA_check_started',dataset=ds,path=str(p));r['bert']=bert_check(p,ds);event('BERT_SHA_check_passed',dataset=ds,path=str(p));break
    except Exception as e:r['errors'].append('bert '+str(p)+': '+str(e))
  if 'bert' not in r:r['errors'].append('Missing matching pretrained BERT: '+repr([str(p) for p in bert_candidates(ds)]))
  # Earlier failed candidates are informational if a later exact asset passed.
  r['warnings']=r.pop('errors');r['errors']=[]
  if 'cache' not in r:r['errors'].append('accepted cache missing or invalid')
  if 'bert' not in r:r['errors'].append('matching BERT missing or invalid')
  r['baseline_checkpoints']={}
  for seed in a.seeds:
   registration=next(x for x in reg if x['dataset']==ds and x['seed']==seed);found=None
   for p in cp_candidates(ds,seed,registration):
    if p.is_file() and sha(p)==registration['expected_checkpoint_SHA256']:found=str(p.resolve());break
   r['baseline_checkpoints'][str(seed)]={'path':found,'eligible_for_replay':bool(found),'expected_SHA256':registration['expected_checkpoint_SHA256'],'if_missing':'paired baseline is trained, never substitute a three-slot checkpoint'}
  if r['errors']:errors +=[ds+': '+s for s in r['errors']]
 report={'status':'ready_for_real_smoke' if not errors else 'blocked','errors':errors,'datasets':resources,'runtime':rt,'output_realpath':str(out),'disk_free_GiB':free,'all_cache_bytes_SHA_verified':True,'actual_forward_verified':False,'TEST_used':False,'downloads':False}
 write(out/'resources.json',report);event('preflight',status=report['status'],errors=errors,output_realpath=str(out),free_GiB=free)
 if errors:raise RuntimeError('Resource preflight blocked; inspect resources.json for exact paths and mismatches')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--datasets',nargs='+',default=list(PROFILES));p.add_argument('--seeds',nargs='+',type=int,default=[2026,2027,2028]);p.add_argument('--gpus',nargs='+',default=['0','1']);p.add_argument('--output',default=os.environ.get('RESULT_ROOT','/root/autodl-tmp/DA_GSCE_IS_Supplement_20261213_results'));main(p.parse_args())
