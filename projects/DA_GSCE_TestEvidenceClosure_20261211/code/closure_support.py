"""Read-only binding to the already-confirmed FinalTest deployment."""
import csv,hashlib,json,os,sys,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
REG=ROOT/'configs/FROZEN_EVIDENCE_TASKS.json'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb')as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def require(v,m):
 if not v:raise RuntimeError(m)
def dump(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.tmp');q.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8');os.replace(str(q),str(p))
def rows(p):
 with Path(p).open(encoding='utf-8-sig',newline='')as f:return list(csv.DictReader(f))
def writecsv(p,rr):
 if not rr:return
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('w',encoding='utf8',newline='')as f:w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
def register():
 r=read(REG);require(len(r['jobs'])==9 and len({j['job_id']for j in r['jobs']})==9,'Nine frozen primary models required')
 for rel,h in r['diagnosis_library_SHA256'].items():require(sha(ROOT/rel)==h,'Accepted diagnosis source changed '+rel)
 for rel,h in r.get('overlay_source_SHA256',{}).items():require(sha(ROOT/rel)==h,'Evidence overlay source changed '+rel)
 return r
def bootstrap(final_root):
 ft=Path(final_root).resolve();require((ft/'configs/FROZEN_REGISTRATION.json').is_file(),'FinalTest code root missing '+str(ft))
 for d in [ft/'original',ft/'original/code',ft/'code',ROOT/'diagnosis_lib']:sys.path.insert(0,str(d))
 return ft

def preflight(final_root,result_root,out,inventory_only=False):
 r=register();v=dict(status='checking',training_performed=False,model_selection=False,TEST_features_read=False,jobs={},warnings=[],errors=[])
 if inventory_only:v['status']='overlay_inventory_passed';dump(out,v);return v
 ft=bootstrap(final_root);res=Path(result_root).resolve()
 require(sha(ft/'configs/FROZEN_REGISTRATION.json')==r['FinalTest_registration_SHA256'],'FinalTest fixed registration differs')
 final=read(ft/'configs/FROZEN_REGISTRATION.json');require(read(res/'STATUS.json')['status']=='final_TEST_completed_frozen18','Final TEST confirmation must have completed')
 require(sha(res/'PRECHECK.json')==r['FinalTest_PRECHECK_SHA256']and sha(res/'PREDICTIONS_SEALED_BEFORE_TARGETS.json')==r['FinalTest_seal_SHA256'],'Confirmed TEST resource or prediction seal changed')
 from ft_support import find,checkpoint_candidates
 assets=read(res/'PRECHECK.json');checked={}
 def pin(p,h):
  p=Path(p);key=str(p)
  if key not in checked:checked[key]=sha(p)
  require(checked[key]==h,'Fixed resource changed '+key)
 for rel,h in final['source_SHA256'].items():pin(ft/rel,h)
 for rel,h in final['evaluation_source_SHA256'].items():pin(ft/rel,h)
 for ds,a in final['assets'].items():
  current=assets['datasets'][ds];pin(current['raw'],a['raw_SHA256']);pin(current['bank'],a['TEST_bank_SHA256']);pin(Path(current['cache'])/'manifest.json',a['data_manifest_SHA256']);pin(current['normalization'],current['normalization_SHA256'])
 for j in r['jobs']:
  try:
   base=res/'test'/j['job_id'];pin(base/'predictions.csv',j['factual_predictions_SHA256']);pin(base/'COMPLETE.json',j['test_complete_SHA256']);pin(res/'scored_predictions'/(j['job_id']+'.csv'),j['scored_predictions_SHA256'])
   full=next(q for q in final['jobs']if q['job_id']==j['job_id']);require(full['variant']=='with_description'and full['checkpoint_SHA256']==j['checkpoint_SHA256'],'Only fixed primary with9 are allowed')
   for n,k in [('protocol.json','protocol_SHA256'),('complete.json','complete_SHA256'),('valid_predictions.csv','valid_CSV_SHA256')]:pin(ft/full['reference']/n,full[k])
   jr=assets['jobs'][j['job_id']];cp=find([jr['checkpoint']]+checkpoint_candidates(full));pin(cp,j['checkpoint_SHA256']);p=read(ft/full['reference']/'protocol.json')
   for n,h in p['pretrained_bert_files_SHA256'].items():pin(Path(jr['bert'])/n,h)
   v['jobs'][j['job_id']]=dict(checkpoint=str(cp),bert=jr['bert'])
  except Exception as e:v['errors'].append(j['job_id']+': '+repr(e))
 v.update(final_root=str(ft),result_root=str(res),evidence_registration_SHA256=sha(REG),FinalTest_registration_SHA256=r['FinalTest_registration_SHA256'],status='ready_fixed_TEST_evidence_inference'if not v['errors']else'blocked_resources')
 dump(out,v);require(not v['errors'],'Evidence preflight failed; see '+str(out));return v