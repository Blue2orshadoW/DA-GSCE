"""Preflight existing assets and runtime before any TRAIN/VALID optimization."""
import argparse,json,os,shutil,sys,time
from pathlib import Path
from resources import ROOT,DATASETS,ARMS,read,write,sha,resource_reports,candidate_values,audit_bert,disk_requirement,validate_code_tree

def event(name,**kw):print(json.dumps(dict(event=name,**kw),ensure_ascii=False),flush=True)
def main(a):
 started=time.perf_counter();target=Path(a.out).resolve();target.parent.mkdir(parents=True,exist_ok=True)
 code=validate_code_tree()
 if a.code_only:
  report={'status':'code_only_passed' if code['status']=='passed' else 'code_only_failed','code':code,'assets_verified':False,'CUDA_verified':False,'actual_forward_verified':False,'training_started':False,'TEST_used':False,'out':str(target)}
  write(target,report);event('preflight',**report);return 0 if code['status']=='passed' else 1
 errors=[];runtime={};resources={};pins=read(ROOT/'configs/resource_pins.json')
 if code['status']!='passed':errors.append('Incomplete package files: '+repr(code['missing_files']))
 try:
  import torch,numpy as np,transformers
  runtime={'python':sys.version.split()[0],'torch':torch.__version__,'numpy':np.__version__,'transformers':transformers.__version__,'CUDA_build':torch.version.cuda,'CUDA_available':torch.cuda.is_available(),'GPU_count':torch.cuda.device_count()}
  if sys.version_info[:2]!=(3,8):errors.append('Formal paired runs require existing Python3.8, current='+runtime['python'])
  if not torch.__version__.startswith('1.9.0'):errors.append('Formal paired runs require Torch1.9.0, current='+runtime['torch'])
  if np.__version__!='1.24.4':errors.append('Use registered NumPy1.24.4, current='+np.__version__)
  if transformers.__version__!='4.30.2':errors.append('Use registered Transformers4.30.2, current='+transformers.__version__)
  if not torch.cuda.is_available():errors.append('CUDA unavailable')
  for gpu in a.gpus:
   if not str(gpu).isdigit() or int(gpu)>=torch.cuda.device_count():errors.append('Configured GPU index unavailable: '+str(gpu))
 except Exception as e:errors.append('Runtime import failed: '+type(e).__name__+': '+str(e))
 reports,report_notes=resource_reports(a.resources)
 # The package's original reader is the exact previously accepted preprocessing
 # source. Only its TRAIN/VALID .npy outputs are opened, never prepared PKL/TEST.
 sys.path.insert(0,str(ROOT/'original'));sys.path.insert(0,str(ROOT/'original/code'))
 try:
  from data_cache import audit_cache
 except Exception as e:
  audit_cache=None;errors.append('Cache reader unavailable: '+type(e).__name__+': '+str(e))
 for ds in a.datasets:
  item={'errors':[],'warnings':[]};resources[ds]=item;cache_candidates,bert_candidates=candidate_values(ds,pins,reports);dp=pins['datasets'][ds]
  event('dataset_resource_check_started',dataset=ds)
  if audit_cache is not None:
   for folder in cache_candidates:
    if not(folder/'manifest.json').is_file():continue
    try:
     event('cache_SHA_check_started',dataset=ds,path=str(folder))
     if sha(folder/'manifest.json')!=dp['cache_manifest_SHA256']:raise ValueError('Manifest SHA differs from accepted cache; do not substitute a regenerated/prepared-PKL cache')
     item['cache']=audit_cache(folder,ds,True);event('cache_SHA_check_passed',dataset=ds,path=item['cache']['path']);break
    except Exception as e:item['warnings'].append({'resource':'cache','path':str(folder),'error':type(e).__name__+': '+str(e)})
  if 'cache' not in item:item['errors'].append({'resource':'cache','expected_manifest_SHA256':dp['cache_manifest_SHA256'],'expected_schema':dp['cache_schema'],'candidate_paths':[str(p) for p in cache_candidates],'error':'Missing or changed accepted TRAIN/VALID memmap cache'})
  for folder in bert_candidates:
   if not folder.is_dir():continue
   try:
    event('BERT_SHA_check_started',dataset=ds,path=str(folder));item['bert']=audit_bert(folder,ds,pins);event('BERT_SHA_check_passed',dataset=ds,path=item['bert']['directory']);break
   except Exception as e:item['warnings'].append({'resource':'bert','path':str(folder),'error':type(e).__name__+': '+str(e)})
  if 'bert' not in item:item['errors'].append({'resource':'bert','candidate_paths':[str(p) for p in bert_candidates],'expected_files_SHA256':dp['bert_files_SHA256'],'error':'Missing or changed matching bin-only BERT directory'})
  item['ready']=not item['errors']
  errors.extend(ds+': '+entry['error'] for entry in item['errors'])
 output=Path(a.result_root).resolve();output.mkdir(parents=True,exist_ok=True)
 pending=a.pending_fits if a.pending_fits is not None else len(a.datasets)*len(a.seeds)*len(a.arms)
 disk=disk_requirement(pending);disk.update(output_realpath=str(output),free_GiB=shutil.disk_usage(output).free/2**30)
 minimum=max(disk['required_GiB'],float(os.environ.get('MIN_FREE_GB','0')))
 disk['required_GiB']=minimum
 if disk['free_GiB']<minimum:errors.append('Actual output mount free %.2fGiB < estimate %.2fGiB; no new fit started'%(disk['free_GiB'],minimum))
 resolved=output/'resolved_resources.json'
 report={'schema':'five_slot_modality_preflight_v1','status':'ready_for_real_smoke' if not errors else 'blocked','datasets':resources,'errors':errors,'runtime':runtime,'resource_reports':report_notes,'resolved_resources':str(resolved),'disk':disk,'all_cache_bytes_SHA_verified':all('cache'in x for x in resources.values()),'actual_forward_verified':False,'training_started':False,'TEST_used':False,'TEST_arrays_materialized':False,'downloads_performed':False,'seconds':time.perf_counter()-started}
 write(resolved,report)
 if target!=resolved:write(target,report)
 event('preflight',status=report['status'],errors=errors,resolved_resources=str(resolved),out=str(target),free_GiB=disk['free_GiB'],required_GiB=minimum,seconds=report['seconds'])
 return 0 if not errors else 1
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',default=str(ROOT/'outputs/preflight.json'));p.add_argument('--resources',default=os.environ.get('RESOURCES_JSON'));p.add_argument('--datasets',nargs='+',choices=DATASETS,default=list(DATASETS));p.add_argument('--seeds',nargs='+',type=int,default=[2026,2027,2028]);p.add_argument('--arms',nargs='+',choices=ARMS,default=list(ARMS));p.add_argument('--gpus',nargs='+',default=os.environ.get('GPUS','0 1').split());p.add_argument('--result-root',default=os.environ.get('RESULT_ROOT','/root/autodl-tmp/DA_GSCE_FiveSlotModalityRetrain_20261217_results'));p.add_argument('--pending-fits',type=int);p.add_argument('--code-only',action='store_true');sys.exit(main(p.parse_args()))
