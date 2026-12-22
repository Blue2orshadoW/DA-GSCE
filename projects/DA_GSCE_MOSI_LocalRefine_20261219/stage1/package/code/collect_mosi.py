"""All-outcome collection; stdlib only. Excludes all model/data/BERT weights."""
import argparse,hashlib,io,json,os,tarfile,time
from pathlib import Path
from resources import ROOT,sha
from workflow_mosi import DEFAULT,write,summarize
ARCHIVE='DA_GSCE_MOSI_TrainAudit_review.tar.gz'
def collect(out):
 out=Path(out).resolve();out.mkdir(parents=True,exist_ok=True)
 try:s=summarize(out)
 except Exception as e:s=dict(status='partial_or_failed',error=repr(e),complete_runs=0,expected_runs=18,TEST_used=False);write(out/'SUMMARY_FAILURE.json',s);write(out/'FINAL_STATUS.json',s)
 write(out/'FINAL_STATUS.json',{k:v for k,v in s.items()if k not in ['per_run','per_preset']})
 entries=[];skip={'__pycache__','.git','.venv','.cache','data','datasets','BERT','bert'}
 for p in out.rglob('*'):
  if not p.is_file()or any(x in skip for x in p.relative_to(out).parts):continue
  if p.name in [ARCHIVE,'COLLECTION_RECEIPT.json','COLLECTION_MANIFEST.json']or p.suffix in ['.pt','.pth','.ckpt','.bin','.npy','.lock','.tmp']:continue
  if p.suffix=='.npz'and p.name!='valid_representations.npz':continue
  if p.suffix not in ['.json','.jsonl','.csv','.log','.md','.txt','.npz','.gz']:continue
  entries.append(('results/'+p.relative_to(out).as_posix(),p))
 for folder in ['code','original','configs','scripts','tests']:
  for p in (ROOT/folder).rglob('*'):
   if p.is_file()and not any(x in skip for x in p.relative_to(ROOT).parts)and p.suffix in ['.py','.json','.sh','.md','.txt']:
    entries.append(('source/'+p.relative_to(ROOT).as_posix(),p))
 for name in ['README_运行.md','requirements.txt','.env.example']:
  p=ROOT/name
  if p.is_file():entries.append(('source/'+name,p))
 manifest={name:dict(SHA256=sha(p),bytes=p.stat().st_size)for name,p in sorted(entries)}
 write(out/'COLLECTION_MANIFEST.json',dict(schema='MOSI_TrainAudit_collection_v1',status=s['status'],members=manifest,TEST_used=False))
 dest=out/ARCHIVE;tmp=out/(ARCHIVE+'.tmp')
 with tarfile.open(tmp,'w:gz',compresslevel=6)as tar:
  for name,p in sorted(entries):tar.add(str(p),arcname=name,recursive=False)
  tar.add(str(out/'COLLECTION_MANIFEST.json'),arcname='COLLECTION_MANIFEST.json',recursive=False)
 os.replace(str(tmp),str(dest))
 receipt=dict(archive=str(dest),archive_name=ARCHIVE,SHA256=sha(dest),bytes=dest.stat().st_size,status=s['status'],complete_runs=s.get('complete_runs',0),expected_runs=s.get('expected_runs',18),members=len(entries)+1,includes_weights=False,includes_original_data=False,includes_derived_VALID_representations=True,TEST_used=False,selection='all prescribed runs retained; VALID summary selection only',created_at=time.strftime('%Y-%m-%d %H:%M:%S'))
 write(out/'COLLECTION_RECEIPT.json',receipt);return receipt
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',default=os.environ.get('RESULT_ROOT',DEFAULT));print(json.dumps(collect(p.parse_args().output),ensure_ascii=False))
