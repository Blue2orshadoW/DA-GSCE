"""CPU QA for encoder12 scope. Synthetic twelve-layer BERT, no GPU/data arrays.

Local random reference files are explicitly QA artifacts, never research BERT.
"""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import argparse,ast,hashlib,json,unittest
from unittest.mock import patch
import torch
BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE/'package'/'code'))
import common
from transformers import BertConfig,BertModel
from receiver_complete import CompleteReceiver
from modality_model import make_modality_receiver_class
from checkpoint_io import register_frozen_bert,make_checkpoint,save_checkpoint,restore_checkpoint,state_sha,FORMAT_DELTA
from optim_policy import optimizer_groups
from last12_scope_policy import apply_last12_blocks,name_encoder12_optimizer_groups,validate_conditional_plan,expected_initial_for_seed,REQUIRED_SIX_CASES
DETAILS={}
torch.set_num_threads(2)

def config():
    return BertConfig(vocab_size=97,hidden_size=16,num_hidden_layers=12,num_attention_heads=2,intermediate_size=32,max_position_embeddings=32,hidden_dropout_prob=.1,attention_probs_dropout_prob=.1)

def receiver(injected=True,reference=None):
    torch.manual_seed(2026)
    cls=make_modality_receiver_class(CompleteReceiver)
    if injected:
        tiny=BertModel(config())
        return cls(None,dataset='MOSI',arm='plain_concat',head_width=128,modality_variant='all_sources',bert=tiny,gradient_checkpointing=True)
    return cls(str(reference),dataset='MOSI',arm='plain_concat',head_width=128,modality_variant='all_sources',gradient_checkpointing=True)

def batch():
    torch.manual_seed(2027)
    return dict(text_ids=torch.tensor([[1,2,3,4],[5,6,7,8]]),attention_mask=torch.ones(2,4,dtype=torch.bool),token_type_ids=torch.zeros(2,4,dtype=torch.long),text_content_mask=torch.tensor([[0,1,1,0],[0,1,1,0]],dtype=torch.bool),audio=torch.randn(2,4,5),audio_mask=torch.ones(2,4,dtype=torch.bool),vision=torch.randn(2,3,20),vision_mask=torch.ones(2,3,dtype=torch.bool),description=torch.randn(2,2,128),description_available=torch.ones(2,2,dtype=torch.bool),y=torch.tensor([-2.4,.6]),ids=['synthetic0','synthetic1'])

class Tests(unittest.TestCase):
    def test_zero_step_eval_state_prediction_rng_and_registration_exact(self):
        m=receiver().eval();b=batch();before=state_sha(m.state_dict());names=list(dict(m.named_parameters()));registered=sum(p.numel() for p in m.parameters());last4=sum(p.numel() for p in m.parameters() if p.requires_grad)
        with torch.no_grad():p0=m(b)['prediction']
        rng=torch.get_rng_state().clone();handle=m._input_grad_handle
        with patch.object(m,'_configure_trainability',side_effect=AssertionError('Old trainability policy called')):
            report=apply_last12_blocks(m)
        self.assertTrue(torch.equal(rng,torch.get_rng_state()));self.assertEqual(before,state_sha(m.state_dict()));self.assertEqual(names,list(dict(m.named_parameters())));self.assertEqual(registered,sum(p.numel() for p in m.parameters()));self.assertIs(handle,m._input_grad_handle)
        with torch.no_grad():p1=m(b)['prediction']
        self.assertTrue(torch.equal(p0,p1));self.assertGreater(report['trainable_parameters'],last4)
        self.assertEqual(report['baseline_last4_trainable_parameters'],last4);self.assertEqual(report['added_trainable_parameters'],sum(p.numel() for layer in m.bert.encoder.layer[:8] for p in layer.parameters()))
        self.assertEqual(m.config['bert_trainable'],'last12_blocks');self.assertEqual(m.last_trainable_layers,12);self.assertEqual(m.config['frozen_encoder_prefix_blocks'],0)
        DETAILS['zero_step']=dict(state_dict_SHA256=before,state_dict_bitwise=True,prediction_bitwise=True,prediction_gap=float((p0-p1).abs().max()),RNG_bitwise=True,registered_parameters=registered,baseline_last4_trainable_parameters=last4,last12_trainable_parameters=report['trainable_parameters'],added_trainable_parameters=report['added_trainable_parameters'],new_parameters=0,input_hook_same=True)

    def test_all12_train_modes_gradients_and_frozen_embeddings_pooler(self):
        m=receiver();report=apply_last12_blocks(m);m.train(True);b=batch();seen=[]
        handle=m.bert.get_input_embeddings().register_forward_hook(lambda module,args,output:seen.append(output.requires_grad))
        for layer in m.bert.encoder.layer:self.assertTrue(layer.training)
        self.assertFalse(m.bert.embeddings.training);self.assertFalse(m.bert.pooler.training)
        self.assertTrue(all(not p.requires_grad for p in m.bert.embeddings.parameters()));self.assertTrue(all(not p.requires_grad for p in m.bert.pooler.parameters()))
        raw=(m(b)['prediction'].float()-b['y']).abs().mean();raw.backward();handle.remove()
        mass=[]
        for layer in m.bert.encoder.layer:
            self.assertTrue(all(p.requires_grad for p in layer.parameters()))
            value=sum(float(p.grad.abs().sum()) for p in layer.parameters() if p.grad is not None);mass.append(value);self.assertGreater(value,0.)
        self.assertTrue(all(p.grad is None for p in m.bert.embeddings.parameters()));self.assertTrue(all(p.grad is None for p in m.bert.pooler.parameters()))
        self.assertTrue(all(bool(torch.isfinite(p.grad).all()) for p in m.parameters() if p.grad is not None));self.assertTrue(seen and all(seen))
        DETAILS['training']=dict(encoder_block_gradient_mass=mass,all12blocks_train=True,all12blocks_gradient=True,embeddings_eval_frozen_no_gradient=True,pooler_eval_frozen_no_gradient=True,checkpointing_enabled=m.gradient_checkpointing,input_grad_hook_observed=True)

    def test_optimizer_only_group_metadata_renamed(self):
        m=receiver();apply_last12_blocks(m);named=[(n,p) for n,p in m.named_parameters() if p.requires_grad]
        groups=optimizer_groups(named,2e-5,1.25e-4,1e-4,'all')
        snapshots=[dict(ids=[id(p) for p in g['params']],lr=g['lr'],initial_lr=g['initial_lr'],weight_decay=g['weight_decay']) for g in groups]
        result=name_encoder12_optimizer_groups(groups)
        self.assertIs(result,groups);self.assertEqual([g['name'] for g in groups],['bert_encoder12','receiver'])
        self.assertEqual(snapshots,[dict(ids=[id(p) for p in g['params']],lr=g['lr'],initial_lr=g['initial_lr'],weight_decay=g['weight_decay']) for g in groups])
        self.assertEqual(sum(p.numel() for p in groups[0]['params']),sum(p.numel() for layer in m.bert.encoder.layer for p in layer.parameters()))
        DETAILS['optimizer']=dict(names=[g['name'] for g in groups],parameter_lists_rates_decay_unchanged_by_rename=True)

    def test_real_delta_registry_and_restore_zero_gap(self):
        asset=BASE/('CPU_QA_ASSETS_TORCH'+('28' if torch.__version__.startswith('2.') else '19'))
        if asset.exists():raise RuntimeError('Refuse to overwrite CPU QA assets '+str(asset))
        reference=asset/'synthetic_random_12layer_BERT_reference';reference.mkdir(parents=True)
        torch.manual_seed(778);BertModel(config()).save_pretrained(str(reference),safe_serialization=False)
        m=receiver(injected=False,reference=reference);self.assertFalse(m.config['bert_injected']);apply_last12_blocks(m);m.eval();b=batch()
        rng=torch.get_rng_state().clone();registry=register_frozen_bert(m,str(reference));self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        self.assertTrue(registry['omitted']);self.assertTrue(all(n.startswith('bert.embeddings.') for n in registry['omitted']));self.assertFalse(any(n.startswith('bert.encoder.') for n in registry['omitted']))
        cp=make_checkpoint(m,dict(scope='explicit synthetic CPU QA only',model_config=m.config),registry)
        self.assertEqual(cp['checkpoint_format'],FORMAT_DELTA)
        self.assertTrue(all(n in cp['state'] for n,p in m.named_parameters() if n.startswith('bert.encoder.')))
        self.assertTrue(all(n in cp['state'] for n,p in m.named_parameters() if n.startswith('bert.pooler.')))
        file=asset/'encoder12_delta_QA.pt';save_checkpoint(file,m,dict(scope='synthetic_CPU_QA_no_research_data'),registry)
        payload=torch.load(file,map_location='cpu',**({'weights_only':False} if torch.__version__.startswith('2.') else {}))
        restored=receiver(injected=False,reference=reference);apply_last12_blocks(restored);restored.eval()
        rng=torch.get_rng_state().clone();audit=restore_checkpoint(restored,payload,bert_dir=str(reference));self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        self.assertEqual(state_sha(m.state_dict()),state_sha(restored.state_dict()))
        with torch.no_grad():p0=m(b)['prediction'];p1=restored(b)['prediction']
        self.assertTrue(torch.equal(p0,p1));self.assertEqual(restored.bert_trainable,'last12_blocks');self.assertTrue(all(p.requires_grad for layer in restored.bert.encoder.layer for p in layer.parameters()))
        DETAILS['delta_checkpoint']=dict(scope='actual checkpoint_io; real local synthetic reference files, not research pretrained weights',format=payload['checkpoint_format'],omitted_embeddings_only=True,all12blocks_stored=True,pooler_stored=True,state_SHA256=audit['full_state_SHA256'],prediction_gap=float((p0-p1).abs().max()),RNG_preserved=True,checkpoint_io_modified=False,assets=str(asset))

    def test_policy_idempotent_and_mode_updates_do_not_refreeze(self):
        m=receiver();a=apply_last12_blocks(m);rng=torch.get_rng_state().clone()
        with patch.object(m,'_configure_trainability',side_effect=AssertionError('Old policy called')):
            m.eval();b=apply_last12_blocks(m);m.train(True);m.eval();m.train(True)
        self.assertEqual(a,b);self.assertTrue(torch.equal(rng,torch.get_rng_state()));self.assertTrue(all(p.requires_grad for layer in m.bert.encoder.layer for p in layer.parameters()));self.assertTrue(all(layer.training for layer in m.bert.encoder.layer));self.assertFalse(m.bert.embeddings.training);self.assertFalse(m.bert.pooler.training)

    def test_source_scope_before_registry_restore_and_same_prediction_AST(self):
        receipt=json.loads((BASE/'SOURCE_PACKAGE_SHA256.json').read_text(encoding='utf-8'));source=Path(receipt['source']);dest=BASE/'package';changed=[]
        for rel,digest in receipt['files'].items():
            self.assertEqual(hashlib.sha256((source/rel).read_bytes()).hexdigest(),digest,rel)
            if hashlib.sha256((dest/rel).read_bytes()).hexdigest()!=digest:changed.append(rel)
        self.assertEqual(changed,['code/train_targeted.py'])
        def tree(path):return ast.parse(path.read_text(encoding='utf-8'))
        old=tree(source/'code'/'train_targeted.py');new=tree(dest/'code'/'train_targeted.py')
        def fn(t,name):return ast.dump(next(n for n in t.body if isinstance(n,ast.FunctionDef) and n.name==name))
        self.assertEqual(fn(old,'prediction_rows'),fn(new,'prediction_rows'))
        text=(dest/'code'/'train_targeted.py').read_text(encoding='utf-8')
        self.assertLess(text.index('scope_report=apply_last12_blocks(model)'),text.index('frozen=register_frozen_bert(model,bert)'))
        self.assertIn('apply_last12_blocks(model);audit=restore_checkpoint(model,cp,bert_dir=bert)',text)
        self.assertIn("out=model(b);raw=(out['prediction'].float()-b['y']).abs().mean()",text)
        DETAILS['source']=dict(copied_files_changed=changed,prediction_rows_AST_identical=True,scalar_head_model_and_checkpoint_io_unchanged=True,policy_before_registry_and_restore=True,raw_L1_expression_unchanged=True)

    def test_conditional_activation_and_per_seed_receipts(self):
        plan=dict(schema='MOSI_LOCAL_STAGE4_CONDITIONAL_LAST12_V1',TEST_used=False,base_raw='lower_head',seeds=[2026],expected_initial_state_SHA256='a'*64,activation=dict(root_authorized=True,all_six_registered_cases_complete=True,completed_cases=list(REQUIRED_SIX_CASES),qualifier_count=0))
        validate_conditional_plan(plan)
        for key,value in (('root_authorized',False),('all_six_registered_cases_complete',False),('qualifier_count',1),('completed_cases',list(REQUIRED_SIX_CASES)[:-1])):
            invalid=dict(plan,activation=dict(plan['activation'],**{key:value}))
            with self.assertRaises(ValueError):validate_conditional_plan(invalid)
        self.assertEqual(expected_initial_for_seed(plan,2026),'a'*64)
        multi=dict(plan,seeds=[2026,2027,2028],expected_initial_state_SHA256={'2026':'a'*64,'2027':'b'*64,'2028':'c'*64})
        self.assertEqual(expected_initial_for_seed(multi,2028),'c'*64)
        with self.assertRaises(ValueError):expected_initial_for_seed(dict(plan,seeds=[2027]),2027)
        DETAILS['activation']=dict(root_only=True,requires_all6complete=True,requires_qualifier0=True,per_seed_SHA_supported=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    report=dict(status='passed' if result.wasSuccessful() else 'failed',tests_run=result.testsRun,failures=len(result.failures),errors=len(result.errors),python=sys.version,torch=torch.__version__,device='cpu',scope='synthetic12layerBERT functional QA, no optimizer steps or real data; delta uses explicitly synthetic local reference',TEST_read=False,GPU_training_started=False,details=DETAILS)
    a.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    sys.exit(0 if result.wasSuccessful() else 1)
