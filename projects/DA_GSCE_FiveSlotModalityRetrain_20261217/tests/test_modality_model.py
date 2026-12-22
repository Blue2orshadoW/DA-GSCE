# -*- coding: utf-8 -*-
'''Synthetic CPU mechanism QA, not training or research results.

The real project CompleteReceiver/SourceContextGSCE forward and Torch layers
are exercised with genuine transformers installed and an explicitly injected
tiny BERT-compatible encoder. Formal data smoke checks must separately use
real pretrained BERT weights and a real TRAIN batch.
'''
from pathlib import Path
import argparse, importlib.util, json, sys, types, unittest, hashlib
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'code'))
from modality_model import (MODALITY_ARMS, SOURCE_MASKS, mask_modality_inputs,
                            make_modality_receiver_class, state_tensor_sha256)

import transformers


def import_parent(source):
    source=Path(source).resolve()
    if not (source/'receiver_complete.py').is_file():
        raise FileNotFoundError('Pass the directory containing real receiver_complete.py: '+str(source))
    sys.path.insert(0,str(source))
    from receiver_complete import CompleteReceiver
    return CompleteReceiver


class TinyConfig:
    hidden_size=16
    vocab_size=41
    type_vocab_size=2
    def to_dict(self):
        return dict(hidden_size=self.hidden_size,vocab_size=self.vocab_size,
                    type_vocab_size=self.type_vocab_size,qa_only=True)


class TinyBert(nn.Module):
    def __init__(self):
        super().__init__()
        self.config=TinyConfig()
        self.embeddings=nn.Embedding(self.config.vocab_size,self.config.hidden_size)
        self.encoder=nn.Module()
        self.encoder.layer=nn.ModuleList([nn.Linear(16,16) for _ in range(6)])
        self.pooler=None
        self.last_attention_mask=None
    def gradient_checkpointing_enable(self):
        self.checkpointing_requested=True
    def gradient_checkpointing_disable(self):
        self.checkpointing_requested=False
    def get_input_embeddings(self):
        return self.embeddings
    def forward(self,input_ids,attention_mask,token_type_ids,return_dict=True):
        if not attention_mask.bool().any(-1).all():
            raise AssertionError('Parent failed to supply safe dummy attention')
        self.last_attention_mask=attention_mask.detach().clone()
        h=self.embeddings(input_ids)
        valid=attention_mask.to(h.dtype)[...,None]
        context=(h*valid).sum(1,keepdim=True)/valid.sum(1,keepdim=True).clamp_min(1)
        for layer in self.encoder.layer:
            h=torch.nn.functional.gelu(layer(h+context*.03))
        return types.SimpleNamespace(last_hidden_state=h)


def batch(dataset='CH_SIMSV2'):
    from profiles import get_profile
    profile=get_profile(dataset)
    generator=torch.Generator().manual_seed(321)
    ids=torch.randint(0,41,(3,7),generator=generator)
    attention=torch.tensor([[1,1,1,1,1,0,0],[1,1,1,1,1,1,1],[0,0,0,0,0,0,0]],dtype=torch.bool)
    content=attention.clone();content[:,0]=False;content[0,4]=False;content[1,6]=False
    return dict(text_ids=ids,attention_mask=attention,token_type_ids=torch.zeros_like(ids),
                text_content_mask=content,text_evidence_mask=content.clone(),
                audio=torch.randn((3,8,profile['audio_dim']),generator=generator),
                audio_mask=torch.tensor([[1,1,1,1,1,0,0,0],[1,1,1,1,1,1,1,0],[0,0,0,0,0,0,0,0]],dtype=torch.bool),
                vision=torch.randn((3,6,profile['vision_dim']),generator=generator),
                vision_mask=torch.tensor([[1,1,1,1,0,0],[1,1,1,1,1,1],[1,1,0,0,0,0]],dtype=torch.bool),
                description=torch.randn((3,2,128),generator=generator),
                description_available=torch.tensor([[1,1],[1,0],[0,1]],dtype=torch.bool),
                y=torch.tensor([-.5,.2,.8]),indices=torch.tensor([4,6,9]))


PARENT=None
WRAPPED=None
DETAILS={}


def model(arm='all_sources',parent=False,width=128,dataset='CH_SIMSV2'):
    torch.manual_seed(2026)
    cls=PARENT if parent else WRAPPED
    kwargs=dict(bert_dir=None,dataset=dataset,arm='plain_concat',
                head_width=width,bert=TinyBert(),gradient_checkpointing=True)
    if not parent:kwargs['modality_arm']=arm
    return cls(**kwargs)


class MechanismTests(unittest.TestCase):
    def test_01_all_arms_have_identical_initial_tensors(self):
        original=model(parent=True)
        reference=state_tensor_sha256(original)
        params=original.parameter_report()
        for arm in MODALITY_ARMS:
            m=model(arm)
            self.assertEqual(reference,state_tensor_sha256(m))
            self.assertEqual(params['registered'],m.parameter_report()['registered'])
            self.assertEqual(params['trainable'],m.parameter_report()['trainable'])
            self.assertEqual(m.arm,'plain_concat')
            self.assertEqual((m.blackbox[0].in_features,m.blackbox[0].out_features),(320,77))
            DETAILS[arm]=dict(initial_state_SHA256=state_tensor_sha256(m),parameters=m.parameter_report())

    def test_02_all_open_replays_actual_parent(self):
        b=batch();a=model(parent=True).eval();m=model().eval()
        with torch.no_grad():
            x=a(b)['prediction'];y=m(b)['prediction']
        torch.testing.assert_close(x,y,rtol=0,atol=0)
        DETAILS['all_open_max_gap']=float((x-y).abs().max())

    def test_03_declared_masks_cover_all_formed_paths(self):
        b=batch()
        for arm,source,units,desc in [('without_T',0,[0,1],None),
                                     ('without_A_and_GA',1,[2,3,6],0),
                                     ('without_V_and_GV',2,[4,5,7],1)]:
            m=model(arm).eval()
            with torch.no_grad():e=m(b)['evidence']
            self.assertFalse(e['source_position_masks'][source].any())
            self.assertFalse(e['present'][:,units].any())
            self.assertEqual(float(e['source_pooled'][:,source].abs().max()),0.)
            self.assertEqual(float(e['h'][:,units].abs().max()),0.)
            self.assertEqual(float(e['vectors'][:,units].abs().max()),0.)
            if desc is not None:
                self.assertFalse(e['description_available'][:,desc].any())
                self.assertEqual(float(e['description'][:,desc].abs().max()),0.)
                self.assertEqual(float(e['alpha'][:,desc].abs().max()),0.)
            for other in range(3):
                if other!=source:self.assertTrue(torch.equal(e['source_position_masks'][other],
                    b[('text_content_mask','audio_mask','vision_mask')[other]]))

    def test_04_wrapper_equals_explicit_same_parent_masking(self):
        b=batch()
        for arm in MODALITY_ARMS:
            p=model(parent=True).eval();m=model(arm).eval()
            with torch.no_grad():
                expected=p(mask_modality_inputs(b,arm))['prediction'];actual=m(b)['prediction']
            torch.testing.assert_close(expected,actual,rtol=0,atol=0)

    def test_05_removed_contents_cannot_change_prediction(self):
        b=batch()
        for arm in MODALITY_ARMS[1:]:
            m=model(arm).eval();altered={k:v.clone() for k,v in b.items()}
            if arm=='without_T':
                altered['text_ids'].fill_(999999);altered['token_type_ids'].fill_(-999)
            else:
                source='audio' if arm=='without_A_and_GA' else 'vision'
                desc=0 if source=='audio' else 1
                altered[source].fill_(float('nan'));altered['description'][:,desc].fill_(float('nan'))
            with torch.no_grad():x=m(b)['prediction'];y=m(altered)['prediction']
            torch.testing.assert_close(x,y,rtol=0,atol=0)
            self.assertTrue(torch.isfinite(y).all())

    def test_06_real_forward_and_backward_are_finite(self):
        b=batch()
        for arm in MODALITY_ARMS:
            m=model(arm).train()
            output=m(b);loss=(output['prediction']-b['y']).abs().mean()
            self.assertTrue(torch.isfinite(loss));loss.backward()
            grads=[(name,p.grad) for name,p in m.named_parameters() if p.grad is not None]
            self.assertTrue(grads)
            for name,grad in grads:self.assertTrue(torch.isfinite(grad).all(),arm+' '+name)
            self.assertGreater(float(m.blackbox[0].weight.grad.abs().sum()),0.)
            self.assertGreater(float(m.blackbox[-1].weight.grad.abs().sum()),0.)
            if arm!='without_T':
                self.assertTrue(any(p.grad is not None and float(p.grad.abs().sum())>0
                                    for p in m.bert.encoder.layer[-1].parameters()))
            if arm=='without_T':
                self.assertTrue(m.bert.last_attention_mask[:,0].bool().all())
                self.assertEqual(int(m.bert.last_attention_mask.sum()),len(b['y']))
            DETAILS.setdefault(arm,{})['gradient_tensors_finite']=len(grads)

    def test_07_input_batches_are_never_mutated(self):
        b=batch();copy={k:v.clone() for k,v in b.items()}
        for arm in MODALITY_ARMS:model(arm).eval()(b)
        for key in b:self.assertTrue(torch.equal(b[key],copy[key]),key)

    def test_08_labels_and_record_ids_do_not_enter_prediction(self):
        b=batch();changed=dict(b);changed['y']=torch.tensor([100.,-100.,99.]);changed['indices']=torch.tensor([991,994,998])
        for arm in MODALITY_ARMS:
            m=model(arm).eval()
            with torch.no_grad():x=m(b)['prediction'];y=m(changed)['prediction']
            torch.testing.assert_close(x,y,rtol=0,atol=0)

    def test_09_width_alias_preserves_initialization(self):
        self.assertEqual(state_tensor_sha256(model(width=77)),state_tensor_sha256(model(width=128)))

    def test_10_invalid_variants_are_rejected(self):
        with self.assertRaises(ValueError):model('wrong')
        with self.assertRaises(ValueError):mask_modality_inputs(batch(),'wrong')
        with self.assertRaises(ValueError):WRAPPED(bert=TinyBert(),dataset='CH_SIMSV2',arm='full')

    def test_11_all_three_dataset_profiles_forward_backward(self):
        profile_results={}
        for dataset in ('CH_SIMS','CH_SIMSV2','MOSI'):
            b=batch(dataset)
            for arm in MODALITY_ARMS:
                m=model(arm,dataset=dataset).train()
                out=m(b)['prediction'];loss=(out-b['y']).abs().mean();loss.backward()
                self.assertTrue(torch.isfinite(out).all())
                self.assertTrue(torch.isfinite(loss))
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None))
                profile_results[dataset+'__'+arm]=dict(scale=m.scale,finite=True,
                    actual_head=[m.blackbox[0].in_features,m.blackbox[0].out_features])
        DETAILS['all_dataset_profiles']=profile_results

    def test_12_variant_keyword_alias(self):
        torch.manual_seed(2026)
        m=WRAPPED(bert_dir=None,dataset='CH_SIMSV2',arm='plain_concat',head_width=128,
                  bert=TinyBert(),modality_variant='without_T')
        self.assertEqual(m.modality_arm,'without_T')
        self.assertEqual(m.modality_variant,'without_T')
        self.assertEqual(m.arm,'plain_concat')
        self.assertEqual(state_tensor_sha256(m),state_tensor_sha256(model('without_T')))
        with self.assertRaises(ValueError):
            WRAPPED(bert=TinyBert(),modality_arm='without_T',modality_variant='without_A_and_GA')


def main():
    global PARENT,WRAPPED
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',default=str(ROOT/'original/code'))
    parser.add_argument('--report',default=str(ROOT/'QA/model_mechanism_cpu.json'))
    args=parser.parse_args()
    torch.set_num_threads(2)
    PARENT=import_parent(args.source);WRAPPED=make_modality_receiver_class(PARENT)
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(MechanismTests))
    report=dict(status='passed' if result.wasSuccessful() else 'failed',scope='synthetic CPU mechanism QA only; not research results',
                test_count=result.testsRun,failures=len(result.failures),errors=len(result.errors),
                torch_version=torch.__version__,genuine_project_receiver=True,
                real_torch_forward_and_gradients=True,bert='explicit TinyBert injection',
                transformers_import_stub_only=False,transformers_version=transformers.__version__,
                pretrained_weights_loaded=False,dataset_loaded=False,training_experiment_performed=False,
                source_dir=str(Path(args.source).resolve()),
                source_files_SHA256={name:hashlib.sha256((Path(args.source)/name).read_bytes()).hexdigest()
                    for name in ['receiver_complete.py','model.py','profiles.py']},
                wrapper_SHA256=hashlib.sha256((ROOT/'code/modality_model.py').read_bytes()).hexdigest(),details=DETAILS)
    path=Path(args.report);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:report[k] for k in ['status','test_count','failures','errors','scope']},ensure_ascii=False))
    if not result.wasSuccessful():raise SystemExit(1)


if __name__=='__main__':main()
