"""Chinese S/K/D predicates and numerical-state reporting."""
import numpy as np
from .ccd_search import solve_sets
from .certificate import category,certificate_accepts

def classification_margin(score, scale=1.):
    return float(min(abs(score+.1*scale),abs(score-.1*scale)))


def explain_trace(trace, epsilon=.05, numerical_guard=2e-5):
    if trace.scale != 1.:
        raise ValueError('This adapter is audited for scale=1 only')
    if epsilon<=2*numerical_guard or numerical_guard<=0:
        raise ValueError('Positive tolerance larger than numerical guards required')
    result=solve_sets(trace,epsilon)
    full=result['full'];s=result['S'];k=result['K'];d=result['D_result']
    low,high=np.tanh(trace.completion_interval(k))*trace.scale
    s_score=result['S_score'];base_safe=classification_margin(full)>numerical_guard
    def safe_point(value):
        return (abs(value-full)+2*numerical_guard<=epsilon and category(value)==category(full)
                and classification_margin(value)>numerical_guard and base_safe)
    point_safe=safe_point(s_score);nominal_s=s.copy();refined=False
    if not point_safe and base_safe:
        # A nominal S can lie just inside epsilon. Re-search the same frozen
        # function with a conservative predicate instead of unnecessarily
        # declaring an entire sample unexplained. E is a safe initial state.
        refined=True;s=np.ones(trace.n,bool)
        order=np.argsort(abs(full-trace.scores(~np.eye(trace.n,dtype=bool))),kind='stable')
        changed=True
        while changed:
            changed=False
            for j in order:
                if not s[j]:continue
                q=s.copy();q[j]=False
                if safe_point(float(trace.scores(q))):s=q;changed=True
        s_score=float(trace.scores(s));point_safe=safe_point(s_score)
    robust_safe=(certificate_accepts(trace.completion_interval(k),full,epsilon,trace.scale,guard=numerical_guard)
                 and base_safe)
    witness_safe=(d['found'] and classification_margin(d['after'])>numerical_guard and base_safe)
    absent=(not d['found'] and not d['budget_exhausted'] and d['cardinality_lower_bound']>=trace.n)
    return dict(prediction=full,category=category(full),S=np.where(s)[0].tolist(),K=np.where(k)[0].tolist(),D=d['removed'],
        S_status='point_verified' if point_safe else 'numerical_margin_unknown',
        S_guarantee='single-deletion locally irreducible for the numerical-guarded predicate' if refined else 'single-deletion locally irreducible for the nominal trace predicate',
        nominal_S=np.where(nominal_s)[0].tolist(),S_refined_for_numerical_margin=refined,S_score=s_score,
        S_inclusion_minimal_claim=False,S_minimum_cardinality_claim=False,
        K_status='completion_bound_verified' if robust_safe else 'numerical_margin_unknown',
        K_quantifier='for every U subset of E minus K, evaluate K union U',
        K_initial_set='all E, independently of S',K_score_interval=[float(low),float(high)],
        D_status=('minimum_cardinality_verified' if d['minimum_cardinality_proved'] else 'feasible_witness') if witness_safe else
                 ('absence_verified' if absent and base_safe else 'unknown'),
        D_scope='untargeted class change, nonempty retained set, binary cached-segment gates',
        D_solver_result=d,epsilon=epsilon,numerical_guard=numerical_guard,
        intervention='zero cached-segment representation with fixed original pooling weights',
        semantic_fault_claim=False,arbitrary_blackbox_applicability_claim=False,
        arithmetic='float64 trace with engineering guards; not a directed-rounding certificate')

