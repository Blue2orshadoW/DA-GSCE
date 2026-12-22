"""CPU genuine-BERT tiny native/trace QA; never opens official TEST inputs."""
import argparse
from pathlib import Path
from closure_support import *
def main(a):
 import numpy as np,torch
 from transformers import BertConfig,BertModel
 bootstrap(a.final_root)
 from receiver_complete import CompleteReceiver
 from evidence_adapter_v2 import EvidenceAdapterV2
 from explain_receiver_v2 import evaluate_case_v2
 from diagnosis_protocol_v2 import get_predicate
 from evidence_exports import TraceCollector,source_state_replay
 torch.set_num_threads(2);torch.manual_seed(31)
 cfg=BertConfig(vocab_size=256,hidden_size=24,num_hidden_layers=2,num_attention_heads=4,intermediate_size=32,hidden_dropout_prob=0.,attention_probs_dropout_prob=0.)
 m=CompleteReceiver(None,'CH_SIMSV2','plain_concat',bert=BertModel(cfg),gradient_checkpointing=False).eval();m.requires_grad_(False);ad=EvidenceAdapterV2(m,2)
 ids=torch.tensor([[101,2,8,7,5,6,3,102]]);batch=dict(text_ids=ids,attention_mask=torch.ones_like(ids),token_type_ids=torch.zeros_like(ids),text_content_mask=(ids!=101)&(ids!=102),audio=torch.randn(1,8,25),audio_mask=torch.ones(1,8,dtype=torch.bool),vision=torch.randn(1,8,177),vision_mask=torch.ones(1,8,dtype=torch.bool),description=torch.randn(1,2,128),description_available=torch.ones(1,2,dtype=torch.bool))
 with torch.no_grad():
  direct=m(batch)['prediction'];e=ad.form_evidence(batch);native=ad.read_evidence(e)['prediction'];require(float(abs(direct-native).max())<2e-5,'Native adapter mismatch')
 tc=TraceCollector();tc.install(ad)
 try:r=evaluate_case_v2(m,ad,e,dict(id='SYNTHETIC_ONLY',index=0,raw_text='synthetic'),.05,20261000,18,get_predicate('CH_SIMSV2'));tc.append('SYNTHETIC_ONLY',e,r['prediction_trace'])
 finally:tc.restore()
 z=source_state_replay(m,ad,e);require(len(z)==32 and abs(z[-1]['native_score']-float(direct[0]))<2e-5,'32-state factual mismatch')
 folder=ROOT/'QA';folder.mkdir(parents=True,exist_ok=True);coeff=tc.save(folder/'synthetic_trace_coefficients.npz')
 with np.load(folder/'synthetic_trace_coefficients.npz',allow_pickle=False)as q:
  reconstructed=float(q['native_scale']*np.tanh(np.maximum(q['b']+q['c_full'][0].sum(0),0.)@q['w']+q['o']));require(abs(reconstructed-r['prediction_trace'])<1e-10,'Saved trace mismatch')
 # Synthetic-only exercise of the figure-source table collector.
 import run_evidence as export
 task=dict(job_id='SYNTHETIC_ONLY',dataset='CH_SIMSV2',seed=0,N=1);out=folder/'synthetic_export_fixture';attempt=out/'jobs/SYNTHETIC_ONLY/attempts/fixture';attempt.mkdir(parents=True,exist_ok=True)
 r.update(target_y=0.,locked_TEST_prediction=r['prediction_native'],dataset='CH_SIMSV2',seed=0,job_id='SYNTHETIC_ONLY');r['coarse_K_verified']=True;r['coarse_K_in_fine_backgrounds']=dict(counterexamples=1,witness=dict(native_raw_score=r['prediction_native'],native_refutes=False))
 (attempt/'per_example.jsonl').write_text(json.dumps(r)+'\n',encoding='utf8');writecsv(attempt/'source_interventions.csv',[dict(id='SYNTHETIC_ONLY',y=0.,factual_native=r['prediction_native'],**v)for v in z])
 summary=dict(job_id='SYNTHETIC_ONLY',dataset='CH_SIMSV2',seed=0,N=1,epsilon_q=.05,max_native_trace_gap_q=r['fine_native_trace_max_abs_gap'],native_reference_states=r['fine_native_reference_states'],exhaustive_trace_states=r['finite_check']['states'],diagnostic_replay_native_states=sum(r['native_query_counts'].values())+32,additional_factual_and_TRAIN_QA_native_head_states=9,total_native_head_state_evaluations=sum(r['native_query_counts'].values())+41,seconds=0.,peak_GPU_allocated_GiB=0.,text_rows_available=0,S_status_counts={},K_status_counts={},D_status_counts={})
 dump(attempt/'summary.json',summary);dump(out/'jobs/SYNTHETIC_ONLY/COMPLETE.json',dict(evidence_registration_SHA256=sha(REG),N=1,artifact_dir=str(attempt.relative_to(out)),files_SHA256={v.name:sha(v)for v in attempt.iterdir()if v.is_file()}))
 saved=export.register;export.register=lambda:dict(jobs=[task])
 try:export_status=export.build_tables(out)
 finally:export.register=saved
 require(len(rows(out/'FORMED_INPUT_INTERVENTIONS_PER_RUN.csv'))==32 and len(rows(out/'DIAGNOSIS_PER_CASE.csv'))==1,'Synthetic figure-source export failed')
 case=rows(out/'DIAGNOSIS_PER_CASE.csv')[0];require(case['coarse_K_refinement_unresolved']=='True'and case['coarse_K_native_refinement_refuted']=='False'and case['returned_counterexample_strength_only']=='False','Trace-only candidate was incorrectly promoted to native refutation')
 pred=get_predicate('MOSI');require(pred.category(-1/6)==0 and pred.category(1/6)==0 and pred.category((-.5-1e-6)/3.)==-1 and pred.category((.5+1e-6)/3.)==1,'MOSI boundaries changed')
 dump(folder/'SELFTEST.json',dict(status='passed',torch=torch.__version__,scope='CPU synthetic genuine tiny BERT; not research performance',official_TEST_features_opened=False,training_performed=False,parameters_updated=False,original_forward_native_adapter_gap=float(abs(direct-native).max()),native_trace_maxgap_q=r['fine_native_trace_max_abs_gap'],native_reference_states=r['fine_native_reference_states'],finite_trace_states=r['finite_check']['states'],source_states=32,coefficients=coeff,MOSI_half_even_and_neighbors_passed=True,synthetic_figure_source_export_passed=True,trace_only_candidate_not_promoted=True))
 print('Evidence CPU tiny QA passed; no formal TEST features read.')
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--final-root',required=True);main(p.parse_args())