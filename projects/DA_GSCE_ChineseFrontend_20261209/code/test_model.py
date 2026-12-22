# -*- coding: utf-8 -*-
"""Synthetic numerical/gradient tests. Random tiny BERT is NOT a research result."""
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import argparse,copy,itertools,json,time,unittest,hashlib
from unittest.mock import patch
import numpy as np
import torch
import transformers
from transformers import BertConfig,BertModel
from model import SourceContextGSCE,two_segment_pool,UNIT_IDS

torch.set_num_threads(2)
TRACE_CHECKS=[]

def tiny():
    return BertModel(BertConfig(vocab_size=97,hidden_size=32,num_hidden_layers=6,
        num_attention_heads=4,intermediate_size=64,max_position_embeddings=32,
        hidden_dropout_prob=.1,attention_probs_dropout_prob=.1))

def model(scope="frozen",fusion="global",checkpoint=False,context=True):
    torch.manual_seed(911)
    return SourceContextGSCE(bert=tiny(),bert_trainable=scope,fusion=fusion,
        use_av_transformer=context,gradient_checkpointing=checkpoint)

def data():
    torch.manual_seed(912)
    tm=torch.tensor([[1,1,1,1,1,1,0,0],[0,0,0,0,0,0,0,0],[1,1,1,1,1,0,0,0]]).bool()
    content=tm.clone();content[0,0]=False;content[0,5]=False;content[2,0]=False;content[2,4]=False
    am=torch.tensor([[1]*6,[0]*6,[1,0,1,0,0,0]]).bool()
    vm=torch.tensor([[1,1,1,1,0],[1,0,0,0,0],[0]*5]).bool()
    ids=torch.randint(1,97,(3,8));ids[~tm]=999
    tt=torch.zeros_like(ids);tt[~tm]=999
    audio=torch.randn(3,6,25);audio[~am]=float("nan")
    vision=torch.randn(3,5,177);vision[~vm]=float("inf")
    desc=torch.randn(3,2,128);av=torch.tensor([[1,1],[0,1],[1,1]]).bool()
    desc[~av]=float("nan")
    return dict(text_ids=ids,attention_mask=tm,token_type_ids=tt,text_content_mask=content,
        audio=audio,audio_mask=am,vision=vision,vision_mask=vm,
        description=desc,description_available=av,y=torch.randn(3),
        unimodal_y=torch.randn(3,3),ids=["synthetic0","synthetic1","synthetic2"])

def first(batch):
    return {k:(v[:1]if isinstance(v,torch.Tensor)else v[:1])for k,v in batch.items()}

class Tests(unittest.TestCase):
    def test_public_shapes_labels_are_ignored(self):
        m=model().eval();b=data()
        with torch.no_grad():a=m(b)
        self.assertEqual(tuple(a["prediction"].shape),(3,))
        self.assertEqual(tuple(a["alpha"].shape),(3,2))
        self.assertEqual(tuple(a["evidence"]["vectors"].shape),(3,8,192))
        self.assertTrue(torch.isfinite(a["prediction"]).all())
        b["y"]=torch.full_like(b["y"],float("nan"));b["unimodal_y"]*=1000;b["ids"]=["other"]*3
        with torch.no_grad():other=m(b)
        self.assertTrue(torch.equal(a["prediction"],other["prediction"]))

    def test_registered_state_is_identical_across_formal_arms(self):
        modes=(("frozen","global"),("last4","global"),("last4","attention"))
        states=[]
        for scope,fusion in modes:
            m=model(scope,fusion);states.append({k:v.detach().clone()for k,v in m.state_dict().items()})
        self.assertEqual(list(states[0]),list(states[1]))
        for state in states[1:]:
            for k,v in states[0].items():self.assertTrue(torch.equal(v,state[k]),k)

    def test_trainability_and_train_modes(self):
        frozen=model().train();self.assertFalse(frozen.bert.training)
        self.assertTrue(all(not p.requires_grad for p in frozen.bert.parameters()))
        self.assertTrue(frozen.global_acceptance_logits.requires_grad)
        self.assertTrue(all(not p.requires_grad for p in frozen.attention_queries.parameters()))
        tuned=model("last4","attention").train()
        self.assertFalse(tuned.bert.embeddings.training)
        self.assertTrue(all(not layer.training for layer in tuned.bert.encoder.layer[:2]))
        self.assertTrue(all(layer.training for layer in tuned.bert.encoder.layer[2:]))
        self.assertTrue(all(not p.requires_grad for layer in tuned.bert.encoder.layer[:2]for p in layer.parameters()))
        self.assertTrue(all(p.requires_grad for layer in tuned.bert.encoder.layer[2:]for p in layer.parameters()))
        self.assertFalse(tuned.global_acceptance_logits.requires_grad)
        self.assertTrue(all(p.requires_grad for p in tuned.attention_queries.parameters()))

    def test_frozen_forward_backward(self):
        m=model().train();b=data();loss=(m(b)["prediction"]-b["y"]).abs().mean();loss.backward()
        self.assertTrue(all(p.grad is None for p in m.bert.parameters()))
        self.assertIsNotNone(m.global_acceptance_logits.grad)
        self.assertGreater(float(m.global_acceptance_logits.grad.abs().sum()),0.)
        self.assertGreater(float(m.audio_project[0].weight.grad.abs().sum()),0.)
        self.assertTrue(all(torch.isfinite(p.grad).all()for p in m.parameters()if p.grad is not None))

    def test_last4_checkpointed_backward(self):
        m=model("last4","attention",checkpoint=True).train();b=data()
        with torch.no_grad():
            for q in m.attention_queries:q.weight.fill_(.01)
        loss=(m(b)["prediction"]-b["y"]).abs().mean();loss.backward()
        self.assertTrue(m.gradient_checkpointing)
        self.assertTrue(all(p.grad is None for p in m.bert.embeddings.parameters()))
        self.assertTrue(all(p.grad is None for layer in m.bert.encoder.layer[:2]for p in layer.parameters()))
        for layer in m.bert.encoder.layer[2:]:
            self.assertGreater(sum(float(p.grad.abs().sum())for p in layer.parameters()if p.grad is not None),0.)
        for q,k in zip(m.attention_queries,m.attention_keys):
            self.assertGreater(float(q.weight.grad.abs().sum()),0.)
            self.assertGreater(float(k.weight.grad.abs().sum()),0.)
        self.assertTrue(all(torch.isfinite(p.grad).all()for p in m.parameters()if p.grad is not None))

    def test_zero_query_matches_global_and_forced_alpha(self):
        g=model("last4","global").eval();a=model("last4","attention").eval();b=data()
        with torch.no_grad():
            pg=g(b);pa=a(b)
            self.assertTrue(torch.equal(pg["prediction"],pa["prediction"]))
            self.assertTrue(torch.equal(pg["alpha"],b["description_available"].float()*.5))
            p0=a(b,force_alpha=0.);p1=a(b,force_alpha=1.)
        self.assertTrue(torch.equal(p0["alpha"],torch.zeros_like(p0["alpha"])))
        self.assertTrue(torch.equal(p1["alpha"],b["description_available"].float()))
        self.assertGreater(float(abs(p0["prediction"]-p1["prediction"]).max()),1e-8)

    def test_whole_description_single_path(self):
        m=model("last4","attention").eval();b=data()
        with torch.no_grad():
            for q in m.attention_queries:q.weight.fill_(.01)
            e=m.form_evidence(b);changed=copy.deepcopy(b)
            changed["description"][:,0]=torch.randn_like(changed["description"][:,0])*3
            ec=m.form_evidence(changed)
            self.assertTrue(torch.equal(e["vectors"][:,:6],ec["vectors"][:,:6]))
            self.assertTrue(torch.equal(e["vectors"][:,7],ec["vectors"][:,7]))
            for j in range(2):
                keep=torch.ones(8,dtype=torch.bool);keep[6+j]=False
                removed=m.read_evidence(e,keep)["prediction"]
                override=torch.ones(2);override[j]=0.
                forced=m(b,force_alpha=override)["prediction"]
                # Other alpha must match factual learned gate, not forced1:
                exact_force=e["alpha_raw"].clone();exact_force[:,j]=0.
                forced=m(b,force_alpha=exact_force)["prediction"]
                torch.testing.assert_close(removed,forced,rtol=0,atol=2e-7)
                absent=copy.deepcopy(b);absent["description_available"][:,j]=False
                natural=m(absent)["prediction"]
                torch.testing.assert_close(removed,natural,rtol=0,atol=2e-7)

    def test_all_subset_trace_both_fusions_and_no_encoder_calls(self):
        for fusion in("global","attention"):
            m=model("last4",fusion).eval();b=first(data())
            if fusion=="attention":
                with torch.no_grad():
                    for q in m.attention_queries:q.weight.fill_(.02)
            counter=[0]
            def inc(*args):counter[0]+=1
            handles=[m.bert.register_forward_hook(inc),m.audio_context.register_forward_hook(inc),
                m.vision_context.register_forward_hook(inc)]
            with torch.no_grad():
                e=m.form_evidence(b);before=counter[0]
                masks=np.asarray(list(itertools.product([False,True],repeat=8)),bool)
                native=m.read_evidence(e,torch.from_numpy(masks))["prediction"].numpy().astype(float)
                t=m.extract_trace(e);q=t.scores(masks)
                self.assertEqual(counter[0],before)
                self.assertEqual(t.n,8);self.assertEqual(t.unit_ids,UNIT_IDS)
                gap=float(abs(native-q).max());self.assertLess(gap,2e-5)
                # Fully independent torch direct evaluation of the same formed masks.
                summed=(e["vectors"]*torch.from_numpy(masks)[...,None]).sum(1)
                direct=(m.blackbox(summed).squeeze(-1)+m.bias).tanh().numpy()
                self.assertTrue(np.array_equal(direct,native.astype(np.float32)))
                TRACE_CHECKS.append(dict(fusion=fusion,states=256,maximum_native_trace_gap=gap,encoder_calls_during_read=0))
            for h in handles:h.remove()

    def test_empty_and_padding_are_safe(self):
        m=model().eval();b=data()
        with torch.no_grad():r=m(b);e=r["evidence"]
        self.assertTrue(torch.isfinite(e["vectors"]).all())
        self.assertFalse(e["present"][1,:4].any())
        self.assertTrue(torch.equal(e["vectors"][1,:4],torch.zeros_like(e["vectors"][1,:4])))
        self.assertFalse(e["present"][2,4:6].any())
        # No rows are discarded when a source is empty.
        self.assertEqual(len(r["prediction"]),3)
        empty=copy.deepcopy(b)
        for k in("audio","vision"):empty[k]=empty[k][:,:0];empty[k+"_mask"]=empty[k+"_mask"][:,:0]
        empty["text_ids"]=empty["text_ids"][:,:0];empty["attention_mask"]=empty["attention_mask"][:,:0]
        empty["token_type_ids"]=empty["token_type_ids"][:,:0];empty["text_content_mask"]=empty["text_content_mask"][:,:0]
        with torch.no_grad():rr=m(empty)
        self.assertTrue(torch.isfinite(rr["prediction"]).all())
        self.assertFalse(rr["evidence"]["present"][:,:6].any())

    def test_exact_temporal_halves_and_mean(self):
        h=torch.arange(18,dtype=torch.float32).reshape(2,3,3)
        mask=torch.tensor([[1,0,1],[0,0,0]]).bool()
        v,w,p,u=two_segment_pool(h,mask)
        self.assertTrue(torch.equal(u[0,0],torch.tensor([1,0,0]).bool()))
        self.assertTrue(torch.equal(u[0,1],torch.tensor([0,0,1]).bool()))
        self.assertTrue(torch.equal((v*w[...,None]).sum(1)[0],h[0,[0,2]].mean(0)))
        self.assertFalse(p[1].any());self.assertTrue(torch.equal(w[1],torch.zeros(2)))

    def test_actual_collate_content_mask_and_alias(self):
        m=model().eval();b=data()
        with torch.no_grad():e=m.form_evidence(b)
        self.assertEqual(int(e["segment_position_masks"][0][0].sum()),4)
        alias=copy.deepcopy(b);alias["text_evidence_mask"]=alias.pop("text_content_mask")
        with torch.no_grad():ea=m.form_evidence(alias)
        self.assertTrue(torch.equal(e["vectors"],ea["vectors"]))
        b["text_evidence_mask"]=b["attention_mask"]
        with self.assertRaises(ValueError):m(b)

    def test_AV_fixed_position_and_projection_control(self):
        m=model().eval();b=data()
        captured=[]
        def before(module,inputs):captured.append(inputs[0].detach().clone())
        handle=m.audio_context.register_forward_pre_hook(before)
        with torch.no_grad():
            m._av(b["audio"],b["audio_mask"],"audio")
            clean=torch.where(b["audio_mask"][...,None],b["audio"],torch.zeros_like(b["audio"]))
            projected=m.audio_project(clean)
        handle.remove()
        diff=captured[0]-torch.where(b["audio_mask"][...,None],projected,torch.zeros_like(projected))
        self.assertGreater(float(diff[0].abs().sum()),0.)
        self.assertTrue(torch.equal(captured[0][~b["audio_mask"]],torch.zeros_like(captured[0][~b["audio_mask"]])))
        noctx=model(context=False).eval()
        with torch.no_grad():
            z,valid=noctx._av(b["audio"],b["audio_mask"],"audio")
            raw=noctx.audio_project(clean)
        self.assertTrue(torch.equal(z,torch.where(valid[...,None],raw,torch.zeros_like(raw))))

    def test_invalid_valid_values_fail_closed(self):
        m=model().eval();b=data();b["audio"][0,0,0]=float("nan")
        with self.assertRaises(ValueError):m(b)
        b=data();b["attention_mask"]=b["attention_mask"].float();b["attention_mask"][0,0]=.2
        with self.assertRaises(ValueError):m(b)
        b=data();b["text_ids"][0,0]=5000
        with self.assertRaises(ValueError):m(b)
        with self.assertRaises(ValueError):m(data(),force_alpha=1.1)
        e=m.form_evidence(data())
        with self.assertRaises(ValueError):m.read_evidence(e,torch.full((3,8),.5))

    def test_trace_requires_eval_readout(self):
        m=model().train();e=m.form_evidence(data())
        with self.assertRaises(RuntimeError):m.extract_trace(e)
        m.eval();self.assertEqual(m.extract_trace(e).n,8)
        m.blackbox[2].train()
        with self.assertRaises(RuntimeError):m.extract_trace(e)

    def test_offline_pretrained_loading_is_strict(self):
        # Mock is an API/fail-closed test, not a real Chinese pretrained model.
        local=Path(__file__).resolve().parent
        good=dict(missing_keys=["pooler.dense.weight","pooler.dense.bias"],unexpected_keys=[],mismatched_keys=[],error_msgs=[])
        with patch("model.BertModel.from_pretrained",return_value=(tiny(),good))as mocked:
            m=SourceContextGSCE(bert_dir=local,bert_trainable="frozen")
            self.assertTrue(mocked.call_args.kwargs["local_files_only"])
            self.assertTrue(mocked.call_args.kwargs["output_loading_info"])
            self.assertFalse(m.config["bert_injected"])
        for key,value in(("missing_keys",["embeddings.word_embeddings.weight"]),
                ("mismatched_keys",[("encoder.layer.0.attention.self.query.weight",(1,1),(32,32))]),
                ("error_msgs",["bad tensor"])):
            bad=dict(missing_keys=[],unexpected_keys=[],mismatched_keys=[],error_msgs=[]);bad[key]=value
            with patch("model.BertModel.from_pretrained",return_value=(tiny(),bad)):
                with self.assertRaises(ValueError):SourceContextGSCE(bert_dir=local)
        with self.assertRaises(FileNotFoundError):
            SourceContextGSCE(bert_dir=local/"__MISSING_RESOURCE_NO_FALLBACK__")
        broken=tiny()
        with torch.no_grad():next(broken.parameters()).fill_(float("nan"))
        with self.assertRaises(ValueError):SourceContextGSCE(bert=broken)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path)
    args=p.parse_args();start=time.perf_counter()
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    report=dict(status="passed"if result.wasSuccessful()else"failed",
        tests=result.testsRun,failures=[str(x)for x in result.failures],errors=[str(x)for x in result.errors],
        scope="synthetic inputs and explicitly injected random tinyBERT; not dataset/model performance",
        pretrained_loader_mock_is_API_only=True,actual_pretrained_Chinese_BERT_loaded=False,
        TRAIN_read=False,VALID_read=False,TEST_read=False,main_experiment_training=False,
        torch=torch.__version__,transformers=transformers.__version__,CPU_threads=torch.get_num_threads(),
        exhaustive_trace_checks=TRACE_CHECKS,seconds=time.perf_counter()-start,
        source_SHA256={f:hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest()for f in("model.py","test_model.py")})
    if args.out:
        args.out.parent.mkdir(parents=True,exist_ok=True)
        args.out.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf8")
    print(json.dumps({k:report[k]for k in("status","tests","torch","transformers","seconds","exhaustive_trace_checks")}))
    sys.exit(0 if result.wasSuccessful()else 1)


