"""Independent finite-domain predicate/CCE tests; no TRAIN, VALID or TEST use."""
import copy
import importlib
import itertools
import json
import os
import sys
import unittest
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code'))
BASE=ROOT
if not (BASE/'vendor/gscd_core/scd.py').is_file():
    BASE=Path(os.environ.get('DA_GSCE_ORIGINAL_ROOT',r'F:\MSA新方向\DA_GSCE_CompleteModel_20261210'))
sys.path.append(str(BASE))
from vendor.gscd_core.scd import SourceNeuronTrace
from vendor.gscd_core.ccd_chinese import explain_trace as legacy_explain
import diagnosis_protocol_v2 as d

COUNTS={'random_traces':0,'exhaustive_states':0,'legacy_comparisons':0}


def trace(n,seed,scale):
    rng=np.random.RandomState(seed)
    t=SourceNeuronTrace.__new__(SourceNeuronTrace)
    t.c=rng.normal(0,.28,(n,7));t.b=rng.normal(0,.3,7)
    t.w=rng.normal(0,.5,7);t.o=float(rng.normal(0,.2));t.n=n;t.scale=scale
    return t


def linear_trace(full,after,scale):
    t=SourceNeuronTrace.__new__(SourceNeuronTrace)
    t.n=2;t.scale=scale;t.c=np.array([[np.arctanh(full)-np.arctanh(after)],[0.]])
    t.b=np.array([10.]);t.w=np.array([1.]);t.o=float(np.arctanh(full)-10.-t.c.sum())
    return t


class PredicateTests(unittest.TestCase):
    def test_mosi_matches_numpy_native_metric_and_ties(self):
        p=d.get_predicate('MOSI')
        raw=np.r_[np.linspace(-3,3,1001),[-.5,.5],
                  np.nextafter([-.5,.5],[-np.inf,-np.inf]),
                  np.nextafter([-.5,.5],[np.inf,np.inf])]
        expected=np.rint(np.clip(raw,-1,1)).astype(int)
        got=np.asarray([p.category(x/3) for x in raw])
        np.testing.assert_array_equal(got,expected)
        np.testing.assert_array_equal(p.categories(raw/3),expected)
        self.assertEqual(p.category(-.5/3),0)
        self.assertEqual(p.category(.5/3),0)
        self.assertEqual(p.metadata()['class_thresholds_native'],[-.5,.5])

    def test_chinese_boundary_policy_unchanged(self):
        for ds in ('CH_SIMS','CH_SIMSV2'):
            p=d.get_predicate(ds)
            self.assertEqual(p.category(-.1),-1)
            self.assertEqual(p.category(.1),0)
            for v in (-1,-.10001,-.1,-.09999,0,.09999,.1,.10001,1):
                self.assertEqual(p.category(v),-1 if v<=-.1 else 0 if v<=.1 else 1)

    def test_invalid_and_explicit_predicate_contract(self):
        with self.assertRaises(ValueError):d.get_predicate('UNKNOWN')
        for x in (float('nan'),float('inf'),-float('inf')):
            with self.assertRaises(ValueError):d.get_predicate('MOSI').category(x)
        with self.assertRaises(ValueError):d.explain_trace(trace(3,4,1))
        with self.assertRaises(ValueError):d.explain_trace(trace(3,4,1),predicate='MOSI',epsilon=4e-5)
        with self.assertRaises(ValueError):d.explain_trace(trace(3,4,1),predicate='MOSI',numerical_guard=0)
        with self.assertRaises(ValueError):d.explain_trace(trace(3,4,3),predicate='CH_SIMS')
        with self.assertRaises(ValueError):d.certificate_accepts([-.1,.1],0,.05,scale=3,predicate='MOSI')
        with self.assertRaises(ValueError):d.sensitivity(trace(3,4,1),'MOSI',readout_budget=-1)
        with self.assertRaises(ValueError):d.sensitivity(trace(3,4,1),'MOSI',bound_budget=1.5)

    def test_point_and_interval_boundary_states_are_not_verified(self):
        p=d.get_predicate('MOSI')
        for v in (-1/6,1/6):
            self.assertFalse(d.certificate_accepts([np.arctanh(v),np.arctanh(v)],v,.05,predicate=p))
        t=linear_trace(.2,-1/6-1e-7,3)
        before=t.scale
        cert=d.explain_trace(t,predicate=p)
        self.assertEqual(t.scale,before)
        self.assertTrue(cert['D_solver_result']['found'])
        self.assertEqual(cert['D_status'],'unknown')
        self.assertFalse(cert['D_solver_result']['budget_exhausted'])
        self.assertLess(p.classification_margin(cert['D_solver_result']['after']),2e-5)
        t=linear_trace(-.1,-.3,1)
        cert=d.explain_trace(t,predicate='CH_SIMS')
        self.assertEqual(cert['S_status'],'numerical_margin_unknown')
        self.assertEqual(cert['K_status'],'numerical_margin_unknown')

    def test_budget_exhaustion_does_not_claim_absence(self):
        t=linear_trace(.4,-.3,3)
        cert=d.explain_trace(t,predicate='MOSI',readout_budget=0,bound_budget=0)
        self.assertEqual(cert['D_status'],'unknown')
        self.assertTrue(cert['D_solver_result']['budget_exhausted'])
        self.assertFalse(cert['D_solver_result']['found'])

    def test_bound_pair_finiteness_and_ulp_hull(self):
        p=d.get_predicate('MOSI')
        tiny=np.spacing(1.)
        self.assertTrue(d.certificate_accepts([tiny,0.],0.,.05,predicate=p))
        with self.assertRaises(ValueError):d.certificate_accepts([.01,0.],0.,.05,predicate=p)
        with self.assertRaises(ValueError):d.certificate_accepts([float('nan'),0.],0.,.05,predicate=p)
        with self.assertRaises(ValueError):d.certificate_accepts([0.,float('inf')],0.,.05,predicate=p)

    def test_delete_all_is_excluded(self):
        t=SourceNeuronTrace.__new__(SourceNeuronTrace)
        t.n=1;t.scale=3.;t.c=np.array([[1.]]);t.b=np.array([1.]);t.w=np.array([1.]);t.o=-1.5
        cert=d.explain_trace(t,predicate='MOSI')
        self.assertFalse(cert['D_solver_result']['found'])
        self.assertEqual(cert['D_status'],'absence_verified')
        self.assertEqual(cert['D'],[])

    def test_exhaustive_random_traces_and_native_scale_not_mutated(self):
        for dataset in ('CH_SIMS','CH_SIMSV2','MOSI'):
            p=d.get_predicate(dataset)
            for n in range(1,9):
                masks=np.asarray(list(itertools.product([False,True],repeat=n)),bool)
                for seed in range(4):
                    t=trace(n,10000+n*13+seed,p.native_scale)
                    frozen=(t.scale,t.c.copy(),t.b.copy(),t.w.copy(),t.o)
                    cert=d.explain_trace(t,predicate=p)
                    q=np.asarray(t.scores(masks))/t.scale
                    full=float(q[-1]);cls=p.category(full)
                    s=np.zeros(n,bool);s[cert['S']]=True
                    k=np.zeros(n,bool);k[cert['K']]=True
                    sq=float(d.score_values_q(t,s))
                    self.assertEqual(p.category(sq),cls)
                    self.assertLessEqual(abs(sq-full),.05+1e-12)
                    # S is only single-deletion locally irreducible.
                    for j in cert['S']:
                        smaller=s.copy();smaller[j]=False;value=float(d.score_values_q(t,smaller))
                        okay=abs(value-full)<=.05 and p.category(value)==cls
                        if cert['S_refined_for_numerical_margin']:
                            okay=(abs(value-full)+4e-5<=.05 and p.category(value)==cls and
                                  p.classification_margin(value)>2e-5 and p.classification_margin(full)>2e-5)
                        self.assertFalse(okay)
                    take=np.all(masks[:,k],axis=1)
                    self.assertTrue(np.all(p.categories(q[take])==cls))
                    self.assertLessEqual(float(abs(q[take]-full).max()),.05+1e-12)
                    feasible=(p.categories(q)!=cls)&(masks.sum(1)>0)
                    minimum=int((n-masks.sum(1))[feasible].min()) if feasible.any() else None
                    r=cert['D_solver_result']
                    if r['found']:
                        self.assertLess(len(cert['D']),n)
                        keep=np.ones(n,bool);keep[cert['D']]=False
                        self.assertNotEqual(p.category(float(d.score_values_q(t,keep))),cls)
                        self.assertAlmostEqual(float(d.score_values_q(t,keep)),r['after'])
                        if r['minimum_cardinality_proved']:self.assertEqual(len(cert['D']),minimum)
                    elif not r['budget_exhausted']:
                        self.assertIsNone(minimum)
                    self.assertEqual(t.scale,frozen[0]);np.testing.assert_array_equal(t.c,frozen[1]);np.testing.assert_array_equal(t.b,frozen[2]);np.testing.assert_array_equal(t.w,frozen[3]);self.assertEqual(t.o,frozen[4])
                    COUNTS['random_traces']+=1;COUNTS['exhaustive_states']+=len(masks)

    def test_legacy_chinese_nominal_sets_and_statuses_match(self):
        for n in range(2,9):
            for seed in range(4):
                t=trace(n,3000+n*11+seed,1.)
                old=legacy_explain(t)
                new=d.explain_trace(t,predicate='CH_SIMS')
                for field in ('S','K','D','S_status','K_status','D_status'):
                    self.assertEqual(new[field],old[field],(n,seed,field))
                COUNTS['legacy_comparisons']+=1


if __name__=='__main__':
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(PredicateTests)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    qa=ROOT/'QA/predicate_v2';qa.mkdir(parents=True,exist_ok=True)
    report=dict(status='passed' if result.wasSuccessful() else 'failed',tests_run=result.testsRun,
                failures=len(result.failures),errors=len(result.errors),**COUNTS,
                scope='Synthetic finite-domain predicate and search QA only; no model training, VALID or TEST evaluation',
                TRAIN_used=False,VALID_used=False,TEST_used=False)
    (qa/'TEST_RESULTS.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    sys.exit(0 if result.wasSuccessful() else 1)
