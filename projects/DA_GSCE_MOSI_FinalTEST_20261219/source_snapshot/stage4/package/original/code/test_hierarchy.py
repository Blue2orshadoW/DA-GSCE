# -*- coding: utf-8 -*-
"""Numerical hierarchy QA; random tiny BERT never reports research performance."""
import argparse, hashlib, itertools, json, sys, time, unittest
from pathlib import Path
sys.dont_write_bytecode = True
p = argparse.ArgumentParser()
p.add_argument('--base-code', default=str(Path(__file__).resolve().parent))
p.add_argument('--cache')
p.add_argument('--out', default=str(Path(__file__).resolve().parents[1]/'QA'/'HIERARCHY_QA.json'))
args, unittest_args = p.parse_known_args()
sys.path.insert(0, str(Path(args.base_code)))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch
from transformers import BertConfig, BertModel
from model import SourceContextGSCE, SourceContextTrace
from hierarchy import HierarchicalEvidence

torch.set_num_threads(2)
RESULTS = []

def make_model(fusion='global', context=True, vocab=97):
    torch.manual_seed(31201)
    bert = BertModel(BertConfig(vocab_size=vocab, hidden_size=32, num_hidden_layers=2,
        num_attention_heads=4, intermediate_size=64, max_position_embeddings=512,
        hidden_dropout_prob=.1, attention_probs_dropout_prob=.1))
    return SourceContextGSCE(bert=bert, fusion=fusion, bert_trainable='frozen',
        use_av_transformer=context).eval()

def batch():
    torch.manual_seed(31202)
    tm = torch.tensor([[1]*11+[0]*2, [0]*13, [1]*5+[0]*8]).bool()
    cm = tm.clone(); cm[0, 0] = False; cm[0, 10] = False; cm[2, 0] = False; cm[2, 4] = False
    am = torch.tensor([[1]*9, [0]*9, [1, 0, 1, 1, 0, 0, 1, 0, 0]]).bool()
    vm = torch.tensor([[1, 1, 1, 0, 1, 1, 0], [1, 0, 0, 0, 0, 0, 0], [0]*7]).bool()
    a = torch.randn(3, 9, 25); a[~am] = float('nan')
    v = torch.randn(3, 7, 177); v[~vm] = float('inf')
    av = torch.tensor([[1, 1], [0, 1], [1, 1]]).bool()
    d = torch.randn(3, 2, 128); d[~av] = float('nan')
    ids = torch.randint(1, 97, (3, 13)); ids[~tm] = 999
    return dict(text_ids=ids, attention_mask=tm, text_content_mask=cm,
        token_type_ids=torch.zeros_like(ids), audio=a, audio_mask=am, vision=v,
        vision_mask=vm, description=d, description_available=av)

def first(b, row=0):
    return {k:(v[row:row+1] if isinstance(v, torch.Tensor) else v[row:row+1]) for k,v in b.items()}

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

@torch.no_grad()
def check_real_or_synthetic(model, b, factor, scope):
    adapter = HierarchicalEvidence(model, factor)
    e = adapter.form_evidence(b)
    old = e['coarse_evidence']
    parent_gap = float((adapter.coarse_vectors_from_children(e)-old['vectors']).abs().max())
    alpha_exact = torch.equal(e['alpha'], old['alpha'])
    coarse_states = torch.tensor(list(itertools.product((False, True), repeat=8)), dtype=torch.bool)
    native = model.read_evidence(old, coarse_states)['prediction']
    fine = adapter.read_evidence(e, adapter.lift_coarse_mask(coarse_states))['prediction']
    score_gap = float((native-fine).abs().max())
    assert score_gap <= 2e-5, score_gap
    assert parent_gap <= 2e-5, parent_gap
    assert alpha_exact
    assert torch.equal(e['vectors'][:, -2:], old['vectors'][:, -2:])
    assert e['formation_hook_calls'] == {'T':1, 'A':1, 'V':1}
    for mi, masks in enumerate(e['segment_position_masks']):
        assert torch.equal(masks.long().sum(1), e['source_position_masks'][mi].long())
        assert int(masks.long().sum(1).max()) <= 1
        for child in range(2*factor):
            parent = old['segment_position_masks'][mi][:, child//factor]
            assert not bool((masks[:, child] & ~parent).any())
    trace = adapter.extract_trace(e, compact=True)
    rng = np.random.RandomState(919)
    states = rng.randint(0,2,size=(256,trace.n)).astype(bool)
    states[0] = False; states[1] = True
    keep = torch.zeros((len(states), adapter.n), dtype=torch.bool)
    keep[:,torch.as_tensor(trace.unit_indices)] = torch.as_tensor(states)
    real = adapter.read_evidence(e, keep)['prediction'].numpy().astype(np.float64)
    trace_gap = float(np.abs(real-trace.scores(states)).max())
    assert trace_gap <= 2e-5
    r = dict(scope=scope, split_factor=factor, registered_fine_units=adapter.n,
        available_fine_units=trace.n, coarse_mask_count=256, fine_random_gate_count=len(states),
        parent_vector_max_abs_gap=parent_gap, coarse_to_fine_score_max_abs_gap=score_gap,
        fine_native_trace_max_abs_gap=trace_gap, alpha_bitwise_unchanged=alpha_exact,
        description_vectors_bitwise_unchanged=True, partition_coverage_and_nesting='passed',
        encoder_calls_once=e['formation_hook_calls'], registry=adapter.registry(e))
    RESULTS.append(r)
    return adapter, e

class Tests(unittest.TestCase):
    def test_all_coarse_masks_and_trace_four_eight_segments(self):
        for fusion in ('global','attention'):
            for factor in (1,2,4):
                check_real_or_synthetic(make_model(fusion),first(batch()),factor,
                    'synthetic inputs + random tiny BERT; no performance evaluation')

    def test_missing_holey_empty_and_projection_control(self):
        b = batch()
        for context in (True,False):
            m = make_model(context=context)
            a = HierarchicalEvidence(m,2)
            e = a.form_evidence(b)
            self.assertTrue(torch.isfinite(e['vectors']).all())
            for mi, masks in enumerate(e['segment_position_masks']):
                self.assertTrue(torch.equal(masks.long().sum(1),e['source_position_masks'][mi].long()))
            with torch.no_grad():
                p = a.read_evidence(e)['prediction']
                q = m.read_evidence(e['coarse_evidence'])['prediction']
            self.assertLessEqual(float((p-q).abs().max()),2e-5)
            self.assertFalse(bool(e['present'][1,:8].any()))
        # A source with zero allocated positions is different from all-padding.
        b = first(batch())
        b['text_ids'] = b['text_ids'][:,:0]; b['attention_mask'] = b['attention_mask'][:,:0]
        b['text_content_mask'] = b['text_content_mask'][:,:0]; b['token_type_ids'] = b['token_type_ids'][:,:0]
        b['audio'] = b['audio'][:,:0]; b['audio_mask'] = b['audio_mask'][:,:0]
        e = HierarchicalEvidence(make_model(),2).form_evidence(b)
        self.assertFalse(bool(e['present'][0,:8].any()))
        self.assertTrue(torch.isfinite(e['vectors']).all())

    def test_fixed_alpha_is_not_recomputed_during_gate_replay(self):
        m = make_model('attention'); b = first(batch())
        h = HierarchicalEvidence(m,2)
        e = h.form_evidence(b, force_alpha=[.2,.8])
        calls = {'encoding':0,'alpha':0}
        def fail(*unused):
            raise AssertionError('Replay attempted to recompute source encoding or alpha')
        originals = (m.form_evidence,m._alpha,m.bert.forward)
        m.form_evidence=fail; m._alpha=fail; m.bert.forward=fail
        try:
            for k in (torch.zeros(h.n),torch.ones(h.n)):
                h.read_evidence(e,k)
            h.extract_trace(e)
        finally:
            m.form_evidence,m._alpha,m.bert.forward=originals
        self.assertTrue(torch.equal(e['alpha'],e['coarse_evidence']['alpha']))

    def test_eval_only_and_malformed_mask(self):
        m = make_model(); h = HierarchicalEvidence(m,2)
        with self.assertRaises(ValueError):HierarchicalEvidence(m,3)
        e = h.form_evidence(first(batch()))
        with self.assertRaises(ValueError):h.lift_coarse_mask(torch.ones(7))
        with self.assertRaises(ValueError):h.read_evidence(e,torch.ones(h.n)*.5)
        m.train()
        with self.assertRaises(RuntimeError):h.form_evidence(first(batch()))
        with self.assertRaises(RuntimeError):h.extract_trace(e)

    def test_unchanged_SCD_CCE_engine_on_fine_domain(self):
        root=Path(__file__).resolve().parents[1]
        self.assertTrue((root/'vendor/gscd_core/scd.py').is_file())
        sys.path.insert(0,str(root))
        from vendor.gscd_core.scd import SourceNeuronTrace
        from vendor.gscd_core.ccd_chinese import explain_trace
        from vendor.gscd_core.certificate import category
        m=make_model();a=HierarchicalEvidence(m,2)
        e=a.form_evidence(first(batch()))
        trace=a.extract_trace(e,compact=True,trace_class=SourceNeuronTrace)
        report=explain_trace(trace,epsilon=.05,numerical_guard=2e-5)
        states=np.asarray(list(itertools.product((False,True),repeat=trace.n)),dtype=bool)
        # Independent finite enumeration checks the returned K over ALL fine
        # completions. Native replay checks the same coefficient domain separately.
        scores=trace.scores(states);full=float(trace.scores(np.ones(trace.n,bool)))
        k=np.zeros(trace.n,bool);k[report['K']]=True
        completions=np.all(states[:,k],axis=1)
        if report['K_status']=='completion_bound_verified':
            self.assertTrue(np.all(np.abs(scores[completions]-full)<=.05))
            self.assertTrue(all(category(q)==category(full) for q in scores[completions]))
        native_keep=torch.zeros((len(states),a.n),dtype=torch.bool)
        native_keep[:,torch.as_tensor(trace.unit_indices)]=torch.from_numpy(states)
        with torch.no_grad():native=a.read_evidence(e,native_keep)['prediction'].numpy().astype(np.float64)
        gap=float(abs(native-scores).max());self.assertLessEqual(gap,2e-5)
        RESULTS.append(dict(scope='synthetic inputs/tiny random BERT + unchanged SCD/CCE engine',
            exhaustive_fine_states=len(states),native_trace_max_abs_gap=gap,
            K_status=report['K_status'],K=report['K'],K_completions=int(completions.sum()),
            K_exhaustive_recheck='passed',D_status=report['D_status']))
    def test_coarse_K_does_not_imply_fine_K(self):
        # Synthetic algebraic counterexample, not a research case/video:
        # each coarse parent cancels internally; a fine completion can expose +1.
        coarse=SourceContextTrace();coarse.c=np.zeros((2,1));coarse.b=np.zeros(1)
        coarse.w=np.ones(1);coarse.o=0.;coarse.n=2;coarse.scale=1.
        fine=SourceContextTrace();fine.c=np.array([[1.],[-1.],[1.],[-1.]])
        fine.b=np.zeros(1);fine.w=np.ones(1);fine.o=0.;fine.n=4;fine.scale=1.
        cs=np.array(list(itertools.product((False,True),repeat=2)))
        fs=np.array(list(itertools.product((False,True),repeat=4)))
        self.assertTrue(np.all(np.abs(coarse.scores(cs))<=.05))
        violations=np.flatnonzero(np.abs(fine.scores(fs))>.05)
        self.assertGreater(len(violations),0)
        RESULTS.append(dict(scope='synthetic quantifier counterexample only',coarse_empty_K=True,
            coarse_completions=4,fine_completions=16,fine_empty_K=False,
            witness_mask=fs[int(violations[0])].astype(int).tolist(),
            witness_prediction=float(fine.scores(fs[int(violations[0])])),full_prediction=0.))

    @unittest.skipUnless(args.cache,'--cache not supplied; real input mechanism QA explicitly unavailable')
    def test_real_TRAIN_VALID_rows_random_tiny_encoder(self):
        import dataio
        store=dataio.PreparedData(args.cache)
        manifest=store.manifest
        self.assertFalse(manifest['TEST_arrays_materialized'])
        self.assertFalse(manifest['TEST_labels_read'])
        # Verify the exact arrays used in this QA against existing immutable pins.
        fields=('audio','vision','audio_mask','vision_mask','text_bert','description','description_available','ids')
        file_pins={k.replace(chr(92),'/'):v for k,v in manifest['cache_files_SHA256'].items()}
        for split in ('train','valid'):
            for field in fields:
                rel=split+'/'+field+'.npy'
                self.assertEqual(sha(Path(args.cache)/rel),file_pins[rel],rel)
            d=store.dataset(split)
            row=dataio.collate_batch([d[0]])
            row={k:v for k,v in row.items() if k not in ('y','unimodal_y','indices')}
            vocab=max(21128,int(row['text_ids'].max())+1)
            check_real_or_synthetic(make_model(vocab=vocab),row,2,
                'real prepared '+split.upper()+' first row + RANDOM tiny BERT; mechanism QA, not pretrained B replay')
            RESULTS[-1]['IDs']=list(row['ids'])
            RESULTS[-1]['cache_identity']=manifest['identity']

if __name__=='__main__':
    start=time.perf_counter()
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    out=Path(args.out);out.parent.mkdir(parents=True,exist_ok=True)
    report=dict(status='passed' if result.wasSuccessful() else 'failed',tests_run=result.testsRun,
        failures=len(result.failures),errors=len(result.errors),skipped=len(result.skipped),
        python=sys.version,torch=torch.__version__,seconds=time.perf_counter()-start,
        scope='random tiny BERT mechanism QA; optional real TRAIN/VALID inputs; NO training/TEST',
        TEST_used=False,pretrained_B_replayed=False,checks=RESULTS,
        source_SHA256={Path(__file__).name:sha(__file__), 'hierarchy.py':sha(Path(__file__).with_name('hierarchy.py'))})
    out.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print('HIERARCHY_QA '+str(out))
    sys.exit(0 if result.wasSuccessful() else 1)


