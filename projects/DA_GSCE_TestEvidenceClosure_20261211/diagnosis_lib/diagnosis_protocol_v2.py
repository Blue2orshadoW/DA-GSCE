"""Explicit dataset predicates for normalized-score S/K/D diagnosis.

The predictor and trace are not modified. Search operates on q = trace score /
trace.scale. Bounds already bound the pre-tanh logit and therefore tanh(bounds)
is in q units. MOSI uses exactly the prediction table's NumPy Acc3 category,
including both raw +/-0.5 ties mapping to neutral. No new predictive method is
claimed: this is a predicate/protocol generalization of the existing CCE search.
"""
import math
import time
import numpy as np

PROTOCOL_VERSION = 'dataset_acc3_q_v2'


class DiagnosisPredicate:
    """Monotone three-class predicate; every public score argument is q."""
    def __init__(self, dataset):
        aliases = {'sims': 'CH_SIMS', 'sims2': 'CH_SIMSV2', 'mosi': 'MOSI',
                   'CH-SIMS': 'CH_SIMS', 'CH-SIMSV2': 'CH_SIMSV2'}
        self.dataset = aliases.get(dataset, dataset)
        if self.dataset not in ('CH_SIMS', 'CH_SIMSV2', 'MOSI'):
            raise ValueError('Unsupported diagnostic dataset: ' + str(dataset))
        self.native_scale = 3. if self.dataset == 'MOSI' else 1.
        threshold = 1./6. if self.dataset == 'MOSI' else .1
        self.lower_q, self.upper_q = -threshold, threshold
        self.lower_in_negative = self.dataset != 'MOSI'

    def category(self, q):
        value = float(q)
        if not math.isfinite(value):
            raise ValueError('Category requires a finite normalized q score')
        if self.dataset == 'MOSI':
            # Do not approximate this by <= at the negative threshold: both
            # raw -.5 and +.5 are neutral under NumPy's half-to-even rounding.
            return int(np.rint(np.clip(value*self.native_scale, -1., 1.)))
        return -1 if value <= self.lower_q else (0 if value <= self.upper_q else 1)

    def categories(self, q):
        values = np.asarray(q, dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError('Categories require finite normalized q scores')
        if self.dataset == 'MOSI':
            return np.rint(np.clip(values*self.native_scale, -1., 1.)).astype(np.int8)
        return np.where(values <= self.lower_q, -1,
                        np.where(values <= self.upper_q, 0, 1)).astype(np.int8)

    def classification_margin(self, q):
        value = float(q)
        if not math.isfinite(value):
            raise ValueError('Classification margin requires a finite q score')
        return float(min(abs(value-self.lower_q), abs(value-self.upper_q)))

    def metadata(self):
        return dict(version=PROTOCOL_VERSION, dataset=self.dataset,
                    score_units='q = native_prediction / native_scale',
                    native_scale=self.native_scale,
                    class_thresholds_q=[self.lower_q, self.upper_q],
                    class_thresholds_native=[self.lower_q*self.native_scale,
                                             self.upper_q*self.native_scale],
                    negative_lower_boundary_inclusive=self.lower_in_negative,
                    neutral_upper_boundary_inclusive=True,
                    prediction_metric_class_definition=(
                        'numpy.rint(numpy.clip(native_score,-1,1)); both +/-0.5 ties neutral'
                        if self.dataset == 'MOSI' else
                        'numpy.searchsorted([-.1,.1],native_score,side=left)-1'),
                    score_tolerance_units='q',
                    physical_truth_claim=False,
                    bound_roundoff_order_policy='hull only for reversed endpoints within 64 float64 eps times max(1,abs(bounds)); larger inversions rejected')


def get_predicate(dataset):
    return dataset if isinstance(dataset, DiagnosisPredicate) else DiagnosisPredicate(dataset)


def _predicate(predicate):
    if predicate is None:
        raise ValueError('An explicit dataset predicate is required')
    return get_predicate(predicate)


def category(value, predicate):
    return _predicate(predicate).category(value)


def classification_margin(value, predicate):
    return _predicate(predicate).classification_margin(value)


def _trace_scale(trace):
    scale = float(trace.scale)
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError('Trace scale must be finite and positive')
    return scale


def score_values_q(trace, keep):
    values = np.asarray(trace.scores(keep), dtype=np.float64)/_trace_scale(trace)
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite trace score')
    return values


def _q_bounds(bounds):
    b = np.asarray(bounds, dtype=np.float64)
    if b.shape != (2,) or not np.isfinite(b).all():
        raise ValueError('A finite logit bound pair is required')
    if b[0] > b[1]:
        # Different float64 reductions of an identical point can invert its
        # endpoints by a few ulps. Preserve both estimates in their hull; reject
        # any larger inconsistency. This is not directed-rounding arithmetic.
        tolerance=64*np.finfo(np.float64).eps*max(1.,float(np.abs(b).max()))
        if b[0]-b[1] > tolerance:
            raise ValueError('Logit bounds are inconsistently ordered')
        b=np.asarray([min(b),max(b)],dtype=np.float64)
    return np.tanh(b)


def certificate_accepts(bounds, factual, epsilon, scale=1., guard=2e-5,
                        predicate=None):
    """Check the entire relaxed interval in q coordinates.

    ``scale`` is retained for call-site compatibility, but must be one: factual
    and epsilon here are normalized. It is not the predictor's native scale.
    """
    p = _predicate(predicate)
    if float(scale) != 1.:
        raise ValueError('certificate_accepts uses q units; scale must be one')
    if not math.isfinite(float(epsilon)) or epsilon <= 0:
        raise ValueError('Positive finite epsilon required')
    if not math.isfinite(float(guard)) or guard < 0:
        raise ValueError('Nonnegative finite guard required')
    factual = float(factual)
    p.category(factual)
    lo, hi = _q_bounds(bounds)
    lo -= guard
    hi += guard
    return bool(lo >= factual-epsilon and hi <= factual+epsilon and
                p.category(lo) == p.category(factual) == p.category(hi))


def sensitivity(trace, predicate, readout_budget=512, bound_budget=4096):
    """Existing cardinality search, with its class predicate made explicit."""
    p = _predicate(predicate)
    if int(readout_budget) != readout_budget or int(bound_budget) != bound_budget:
        raise ValueError('Integer search budgets required')
    if readout_budget < 0 or bound_budget < 0:
        raise ValueError('Nonnegative search budgets required')
    t0 = time.perf_counter()
    n = int(trace.n)
    if n < 1:
        raise ValueError('At least one available evidence unit is required')
    ones = np.ones(n, bool)
    factual = float(score_values_q(trace, ones))
    cls = p.category(factual)
    counts = dict(readouts=0, bound_evaluations=0, pruned_subtrees=0)
    values = {}
    inc, incscore, stopped, closed = None, None, False, 0

    def observe(chosen):
        nonlocal inc, incscore, stopped
        code = tuple(sorted(chosen))
        if code not in values:
            if counts['readouts'] >= readout_budget:
                stopped = True
                return None
            keep = ones.copy()
            keep[list(code)] = False
            values[code] = float(score_values_q(trace, keep))
            counts['readouts'] += 1
        val = values[code]
        if p.category(val) != cls and len(code) < n and (inc is None or len(code) < len(inc)):
            inc, incscore = code, val
        return val

    effects = []
    for j in range(n):
        val = observe([j])
        effects.append(0. if val is None else factual-val)
    if inc is None:
        for direction in ((1,) if cls > 0 else ((-1,) if cls < 0 else (1, -1))):
            chosen = []
            for j in sorted(range(n), key=lambda j: -direction*effects[j]):
                if len(chosen) >= n-1:
                    break
                chosen.append(j)
                val = observe(chosen)
                if stopped or (val is not None and p.category(val) != cls):
                    break

    def dfs(chosen, remaining, k):
        nonlocal stopped
        r = k-len(chosen)
        if r == 0:
            observe(chosen)
            return
        if len(remaining) < r:
            return
        if counts['bound_evaluations'] >= bound_budget:
            stopped = True
            return
        counts['bound_evaluations'] += 1
        lo, hi = trace.removal_cardinality_interval(chosen, remaining, r)
        # Retain the original conservative 2e-7 logit-space pruning slack.
        # Monotonicity of the dataset predicate handles inclusive/exclusive ties.
        loq, hiq = _q_bounds([lo-2e-7, hi+2e-7])
        possible = p.category(loq) != cls or p.category(hiq) != cls
        if not possible:
            counts['pruned_subtrees'] += 1
            return
        if r == len(remaining):
            observe(chosen+remaining)
            return
        j, rest = remaining[0], remaining[1:]
        dfs(chosen+[j], rest, k)
        if stopped or (inc is not None and len(inc) == k):
            return
        dfs(chosen, rest, k)

    order = sorted(range(n), key=lambda j: -abs(effects[j]))
    for k in range(1, n):
        if inc is not None and k >= len(inc):
            break
        dfs([], order, k)
        if stopped or (inc is not None and len(inc) == k):
            break
        closed = k
    return dict(removed=list(inc or []), after=incscore, found=inc is not None,
                minimum_cardinality_proved=inc is not None and len(inc) == closed+1,
                cardinality_lower_bound=closed+1,
                cardinality_upper_bound=None if inc is None else len(inc),
                budget_exhausted=stopped, counts=counts,
                seconds=time.perf_counter()-t0,
                readout_budget=int(readout_budget), bound_budget=int(bound_budget),
                score_units='q', native_scale=p.native_scale)


def solve_sets(trace, eps=.05, predicate=None, numerical_guard=2e-5,
               readout_budget=512, bound_budget=4096):
    p = _predicate(predicate)
    if int(trace.n) < 1:
        raise ValueError('At least one available evidence unit is required')
    one = np.ones(trace.n, bool)
    full = float(score_values_q(trace, one))
    cls = p.category(full)
    vals = score_values_q(trace, ~np.eye(trace.n, dtype=bool))
    order = np.argsort(abs(full-vals), kind='stable')
    s, k = one.copy(), one.copy()
    changed = True
    while changed:
        changed = False
        for j in order:
            if not s[j]:
                continue
            candidate = s.copy()
            candidate[j] = False
            value = float(score_values_q(trace, candidate))
            if abs(value-full) <= eps and p.category(value) == cls:
                s, changed = candidate, True
    changed = True
    while changed:
        changed = False
        for j in order:
            if not k[j]:
                continue
            candidate = k.copy()
            candidate[j] = False
            if certificate_accepts(trace.completion_interval(candidate), full,
                                   eps, guard=numerical_guard, predicate=p):
                k, changed = candidate, True
    d = sensitivity(trace, p, readout_budget=readout_budget, bound_budget=bound_budget)
    removed = np.zeros(trace.n, bool)
    removed[d['removed']] = True
    return dict(S=s, K=k, D=removed, S_score=float(score_values_q(trace, s)),
                K_score=float(score_values_q(trace, k)), D_result=d, full=full)


def explain_trace(trace, epsilon=.05, numerical_guard=2e-5, predicate=None,
                  readout_budget=512, bound_budget=4096):
    p = _predicate(predicate)
    scale = _trace_scale(trace)
    if scale not in (1., p.native_scale):
        raise ValueError('Trace scale does not match native or normalized dataset scores')
    if (not math.isfinite(float(epsilon)) or not math.isfinite(float(numerical_guard)) or
            epsilon <= 2*numerical_guard or numerical_guard <= 0):
        raise ValueError('Positive finite tolerance larger than twice the guard required')
    result = solve_sets(trace, epsilon, p, numerical_guard,
                        readout_budget=readout_budget, bound_budget=bound_budget)
    full, s, k, d = result['full'], result['S'], result['K'], result['D_result']
    low, high = _q_bounds(trace.completion_interval(k))
    s_score = result['S_score']
    base_safe = p.classification_margin(full) > numerical_guard

    def safe_point(value):
        return bool(abs(value-full)+2*numerical_guard <= epsilon and
                    p.category(value) == p.category(full) and
                    p.classification_margin(value) > numerical_guard and base_safe)

    point_safe = safe_point(s_score)
    nominal_s, refined = s.copy(), False
    if not point_safe and base_safe:
        refined = True
        s = np.ones(trace.n, bool)
        order = np.argsort(abs(full-score_values_q(trace, ~np.eye(trace.n, dtype=bool))), kind='stable')
        changed = True
        while changed:
            changed = False
            for j in order:
                if not s[j]:
                    continue
                candidate = s.copy()
                candidate[j] = False
                if safe_point(float(score_values_q(trace, candidate))):
                    s, changed = candidate, True
        s_score = float(score_values_q(trace, s))
        point_safe = safe_point(s_score)
    robust_safe = (certificate_accepts(trace.completion_interval(k), full, epsilon,
                                      guard=numerical_guard, predicate=p) and base_safe)
    witness_safe = (d['found'] and p.category(d['after']) != p.category(full) and
                    p.classification_margin(d['after']) > numerical_guard and base_safe)
    absent = (not d['found'] and not d['budget_exhausted'] and
              d['cardinality_lower_bound'] >= trace.n)
    return dict(prediction=full, prediction_native=full*p.native_scale,
                category=p.category(full), S=np.flatnonzero(s).tolist(),
                K=np.flatnonzero(k).tolist(), D=d['removed'],
                S_status='point_verified' if point_safe else 'numerical_margin_unknown',
                S_guarantee=('single-deletion locally irreducible for the numerical-guarded predicate'
                             if refined else 'single-deletion locally irreducible for the nominal trace predicate'),
                nominal_S=np.flatnonzero(nominal_s).tolist(),
                S_refined_for_numerical_margin=refined, S_score=s_score,
                S_inclusion_minimal_claim=False, S_minimum_cardinality_claim=False,
                K_status='completion_bound_verified' if robust_safe else 'numerical_margin_unknown',
                K_quantifier='for every U subset of E minus K, evaluate K union U',
                K_initial_set='all E, independently of S', K_score_interval=[float(low), float(high)],
                K_minimum_cardinality_claim=False,
                D_status=(('minimum_cardinality_verified' if d['minimum_cardinality_proved'] else 'feasible_witness')
                          if witness_safe else ('absence_verified' if absent and base_safe else 'unknown')),
                D_scope='untargeted class change, nonempty retained set, binary cached-segment gates',
                D_solver_result=d, epsilon=epsilon, numerical_guard=numerical_guard,
                predicate=p.metadata(), protocol_version=PROTOCOL_VERSION,
                score_units='q', trace_output_scale=scale, native_scale=p.native_scale,
                intervention='zero formed-evidence representation with fixed original pooling weights',
                semantic_fault_claim=False, arbitrary_blackbox_applicability_claim=False,
                arithmetic='float64 trace with engineering guards; not a directed-rounding certificate')
