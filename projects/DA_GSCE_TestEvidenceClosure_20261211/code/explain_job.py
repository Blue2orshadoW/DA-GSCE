"""One fixed main-model TEST explanation run. No training or model selection."""
import argparse,time,json
from pathlib import Path
from closure_support import *

def main(a):
 import numpy as np,torch
 from torch.utils.data import DataLoader
 ft=bootstrap(a.final_root)
 from receiver_complete import CompleteReceiver
 from checkpoint_io import restore_checkpoint,state_sha
 from test_data import TestFeatures
 from dataio import collate_batch,PreparedData
 from profile_data import ProfileDataset
 from evidence_adapter_v2 import EvidenceAdapterV2
 from explain_receiver_v2 import evaluate_case_v2,native_scores
 from explain_complete import one_record
 from diagnosis_protocol_v2 import get_predicate
 from evidence_exports import TraceCollector,source_state_replay
 from case_text import CaseText
 r=register();task=next(j for j in r['jobs']if j['job_id']==a.job);final=read(ft/'configs/FROZEN_REGISTRATION.json');job=next(j for j in final['jobs']if j['job_id']==a.job);res=Path(a.result_root);pre=read(res/'PRECHECK.json');assets=pre['datasets'][task['dataset']];p=read(ft/job['reference']/'protocol.json');context=read(a.preflight);jr=context['jobs'][a.job];require(context['evidence_registration_SHA256']==sha(REG),'Preflight evidence version differs')
 torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
 require(torch.cuda.is_available()or a.device=='cpu','CUDA required')
 model=CompleteReceiver(jr['bert'],task['dataset'],'plain_concat',head_width=128,gradient_checkpointing=True);restored=restore_checkpoint(model,jr['checkpoint'],bert_dir=jr['bert']);require(restored['full_state_SHA256']==task['full_state_SHA256'],'Frozen full state differs')
 model.requires_grad_(False);model.to(a.device).eval();adapter=EvidenceAdapterV2(model,split_factor=2);predicate=get_predicate(task['dataset'])
 keys=['text_ids','attention_mask','token_type_ids','text_content_mask','audio','audio_mask','vision','vision_mask','description','description_available']
 def inputs(batch):
  out={k:batch[k].to(a.device)for k in keys};require('y'not in out and 'unimodal_y'not in out,'Label leak');return out
 # Real TRAIN-only smoke of actual checkpoint/input path; no optimizer or labels.
 manifest=read(Path(assets['cache'])/'manifest.json');train=PreparedData(assets['cache']).dataset('train')if manifest['schema']=='ChineseFrontend_SIMSv2_full_positions_v2'else ProfileDataset(assets['cache'],'train',task['dataset']);tb=collate_batch([train[0],train[1]])
 with torch.no_grad():
  ti=inputs(tb);normal=model(ti)['prediction'];te=adapter.form_evidence(ti);formed=adapter.read_evidence(te)['prediction'];train_gap=float(abs(normal-formed).max())
 require(train_gap/model.scale<=r['numerical_guard_q'],'Actual TRAIN adapter forward mismatch')
 train_ids=list(tb['ids']);del train,tb,ti,te
 dataset=TestFeatures(task['dataset'],assets,final['assets'][task['dataset']]);reference=rows(res/'test'/a.job/'predictions.csv');scored=rows(res/'scored_predictions'/(a.job+'.csv'))
 require([x['id']for x in reference]==list(dataset.ids)==[x['id']for x in scored],'TEST identity mismatch');require(len(dataset)==task['N'],'Full TEST required')
 texts=CaseText(task['dataset'],final['assets'][task['dataset']],ft,prepared_override=__import__('os').environ.get('PREPARED_'+task['dataset']))
 jobbase=Path(a.output)/'jobs'/a.job;attempt=jobbase/'attempts'/time.strftime('%Y%m%d_%H%M%S');attempt.mkdir(parents=True,exist_ok=False)
 dump(attempt/'TRAIN_INPUT_QA.json',dict(status='passed',split='TRAIN_first_two',IDs=train_ids,native_adapter_max_gap=train_gap,training_performed=False,labels_used=False))
 coeff=TraceCollector();coeff.install(adapter);allrows=[];interventions=[];start=time.perf_counter();normal_gap=0.;factual_gap=0.;text_available=0
 loader=DataLoader(dataset,batch_size=int(p['eval_batch_size']),shuffle=False,num_workers=0,collate_fn=collate_batch)
 try:
  with (attempt/'per_example.jsonl').open('w',encoding='utf8')as fout,(attempt/'source_text.jsonl').open('w',encoding='utf8')as tout:
   for bi,batch in enumerate(loader):
    with torch.no_grad():
     feature=inputs(batch);e=adapter.form_evidence(feature);factual=e['original_forward_prediction'];fine=adapter.read_evidence(e)['prediction']
     if bi==0:normal_gap=float(abs(model(feature)['prediction']-factual).max());require(normal_gap/model.scale<=r['numerical_guard_q'],'Independent normal forward mismatch')
    for row,sid in enumerate(batch['ids']):
     ix=len(allrows);ref=reference[ix];require(sid==ref['id'],'TEST ordering changed');locked=float(ref['prediction']);gap=abs(float(factual[row])-locked);factual_gap=max(factual_gap,gap);require(gap/model.scale<=r['numerical_guard_q']and abs(float(fine[row])-locked)/model.scale<=r['numerical_guard_q'],'Factual does not match sealed TEST score '+sid)
     single=one_record(e,row,len(batch['ids']));record=dict(index=ix,id=sid,raw_text='',receiver_arm='plain_concat')
     result=evaluate_case_v2(model,adapter,single,record,r['epsilon_q'],r['reference_rng_base']+ix,r['max_fine_units'],predicate)
     require(abs(result['prediction_native']-locked)/model.scale<=r['numerical_guard_q'],'Diagnostic factual differs from sealed prediction')
     cw=result['coarse_K_in_fine_backgrounds']['witness'];candidate=bool(result['coarse_K_verified']and result['coarse_K_in_fine_backgrounds']['counterexamples']>0);result['coarse_refinement_status']='refuted_native_witness'if candidate and cw and cw.get('native_refutes')is True else('unresolved_native_roundoff'if candidate else'no_counterexample_found')
     coeff.append(sid,single,result['prediction_trace']);source=source_state_replay(model,adapter,single);require(abs(source[-1]['native_score']-locked)/model.scale<=r['numerical_guard_q'],'Source all-open mismatch')
     # Labels are attached only after model/solver results exist, from sealed scores.
     result.update(target_y=float(scored[ix]['y']),target_origin='already-sealed FinalTest scored_predictions; reporting only',locked_TEST_prediction=locked,locked_factual_native_gap=gap,dataset=task['dataset'],seed=task['seed'],job_id=a.job,split='TEST',additional_source_native_queries=32,weight_state_SHA256=task['full_state_SHA256'])
     text=texts.get(sid);text_available+=text.get('status')=='available';result.update(source_text_status=text.get('status'),source_text_reference=dict(file='source_text.jsonl',id=sid,index=ix));tout.write(json.dumps(dict(text,index=ix,id=sid),ensure_ascii=False,allow_nan=False)+'\n')
     for z in source:interventions.append(dict(index=ix,id=sid,y=float(scored[ix]['y']),factual_native=locked,**z))
     allrows.append(result);fout.write(json.dumps(result,ensure_ascii=False,allow_nan=False)+'\n');fout.flush()
     if ix==0 or(ix+1)%25==0:print(json.dumps(dict(event='explained',job=a.job,done=ix+1,N=task['N'],seconds=time.perf_counter()-start)),flush=True)
 finally:coeff.restore()
 require(len(allrows)==task['N']and dataset.target_arrays_materialized is False,'Incomplete TEST or target materialized in feature path')
 require(state_sha(model.state_dict())==task['full_state_SHA256'],'Prediction weights changed during diagnosis')
 writecsv(attempt/'source_interventions.csv',interventions);trace_info=coeff.save(attempt/'trace_coefficients.npz');dump(attempt/'trace_coefficients_manifest.json',trace_info)
 summary=dict(status='completed',scope='full fixed TEST formed-evidence diagnosis; not retraining',dataset=task['dataset'],seed=task['seed'],job_id=a.job,N=len(allrows),expected_TEST_N=task['N'],full_TEST=True,TEST_used_for_model_selection=False,training_performed=False,evidence_registration_SHA256=sha(REG),frozen_FinalTest_registration_SHA256=r['FinalTest_registration_SHA256'],checkpoint_SHA256=task['checkpoint_SHA256'],full_state_SHA256=task['full_state_SHA256'],state_after_SHA256=state_sha(model.state_dict()),factual_native_max_gap=factual_gap,separate_first_batch_normal_gap=normal_gap,epsilon_q=r['epsilon_q'],guard_q=r['numerical_guard_q'],predicate=predicate.metadata(),source_encoding_records=len(allrows),separate_TEST_normal_forward_records=min(int(p['eval_batch_size']),task['N']),TRAIN_QA_normal_records=2,TRAIN_QA_adapter_formation_records=2,coarse_lift_checks=sum(z['coarse_lift_states']for z in allrows),native_reference_states=sum(z['fine_native_reference_states']for z in allrows),exhaustive_trace_states=sum(z['finite_check']['states']for z in allrows),diagnostic_replay_native_states=sum(sum(z['native_query_counts'].values())+z['additional_source_native_queries']for z in allrows),additional_factual_and_TRAIN_QA_native_head_states=2*len(allrows)+min(int(p['eval_batch_size']),task['N'])+6,total_native_head_state_evaluations=sum(sum(z['native_query_counts'].values())+z['additional_source_native_queries']for z in allrows)+2*len(allrows)+min(int(p['eval_batch_size']),task['N'])+6,native_count_scope='readout state evaluations; not all are full encoder/network calls; source32 requests can duplicate effective states when evidence is absent',max_native_trace_gap_q=max(z['fine_native_trace_max_abs_gap']for z in allrows),text_status=texts.status,text_rows_available=text_available,trace_coefficients=trace_info,seconds=time.perf_counter()-start,timing_scope='explanation loop plus derived export; excludes model restoration, source dataset and prepared loading, and prior TRAIN QA',peak_GPU_allocated_GiB=torch.cuda.max_memory_allocated()/2**30 if a.device.startswith('cuda')else 0.,source_intervention_scope='post-formation gate changes; no raw reencoding or retraining')
 for key in ['S_status','K_status','D_status']:
  from collections import Counter
  summary[key+'_counts']=dict(Counter(z['fine_certificate'][key]for z in allrows))
 dump(attempt/'summary.json',summary);files={str(v.relative_to(attempt)):sha(v)for v in attempt.iterdir()if v.is_file()};dump(jobbase/'COMPLETE.json',dict(status='completed',job_id=a.job,evidence_registration_SHA256=sha(REG),checkpoint_SHA256=task['checkpoint_SHA256'],N=task['N'],artifact_dir=str(attempt.relative_to(Path(a.output))),files_SHA256=files));print('COMPLETE '+json.dumps(summary),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--job',required=True);p.add_argument('--final-root',required=True);p.add_argument('--result-root',required=True);p.add_argument('--preflight',required=True);p.add_argument('--output',required=True);p.add_argument('--device',default='cuda:0');main(p.parse_args())