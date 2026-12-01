#!/usr/bin/env python3
"""Finite checks for the normalization obstruction paper. Finite experiments do not prove asymptotics.

Uses exact rational path enumeration and an independently implemented count DP,
then high precision roots, rational Lyapunov identities, and finite-prefix tests.
Run: python3 explore.py
"""
from collections import defaultdict
from fractions import Fraction as F
from pathlib import Path
import itertools
import json
import math
import random
import time

import mpmath as mp
import numpy as np

mp.mp.dps = 80
OUT = Path(__file__).resolve().parent / "checks"
OUT.mkdir(exist_ok=True)
REPORT = {}


def exact_paths(xs, ws, beta, n):
    """Full histories, transition implemented as innovation + parent choices."""
    law = {(i,): w for i, w in enumerate(ws) if w}
    for _ in range(n):
        nxt = defaultdict(F)
        for path, prob in law.items():
            mass = sum(xs[i] for i in path)
            for k, w in enumerate(ws):
                if w:
                    nxt[path + (k,)] += prob * beta * w
            for parent in path:
                nxt[path + (parent,)] += prob * (1-beta) * xs[parent] / mass
        law = {path: prob for path, prob in nxt.items() if prob}
    assert sum(law.values()) == 1
    return law


def exact_counts(xs, ws, beta, n):
    """Counts plus initial type; no parent-by-parent enumeration."""
    k = len(xs)
    law = {}
    for i, w in enumerate(ws):
        if w:
            c = [0]*k
            c[i] = 1
            law[(i, tuple(c))] = w
    for _ in range(n):
        nxt = defaultdict(F)
        for (initial, c), prob in law.items():
            mass = sum(x*v for x, v in zip(xs, c))
            for i in range(k):
                transition = beta*ws[i] + (1-beta)*xs[i]*c[i]/mass
                if transition:
                    cc = list(c)
                    cc[i] += 1
                    nxt[(initial, tuple(cc))] += prob*transition
        law = dict(nxt)
    assert sum(law.values()) == 1
    return law


def aggregate_paths(law, k):
    out = defaultdict(F)
    for path, p in law.items():
        c = tuple(path.count(i) for i in range(k))
        out[(path[0], c)] += p
    return dict(out)


def tv(p, q):
    return sum(abs(p.get(k, 0)-q.get(k, 0)) for k in p.keys() | q.keys())/2


def check_exact():
    xs = [F(1,4), F(1,2), F(3,4)]
    ws = [F(3,5), F(3,10), F(1,10)]
    t = ws[-1]
    collapsed = [ws[0]+t, ws[1], F(0)]
    cases = 0
    for beta in [F(0), F(1,100), F(1,3), F(1,2), F(99,100), F(1)]:
        for n in range(6):
            p = exact_paths(xs, ws, beta, n)
            q = exact_paths(xs, collapsed, beta, n)
            assert aggregate_paths(p, 3) == exact_counts(xs, ws, beta, n)
            assert aggregate_paths(q, 3) == exact_counts(xs, collapsed, beta, n)
            actual = tv(p, q)
            expected = 1-(1-t)*(1-beta*t)**n
            assert actual == expected
            assert actual <= (1+beta*n)*t <= (n+1)*t
            no_tail = sum(v for path, v in p.items() if 2 not in path)
            assert no_tail == (1-t)*(1-beta*t)**n
            # Pointwise dominance on histories in the truncated support.
            assert all(q.get(path, 0) >= val for path, val in p.items() if 2 not in path)
            cases += 1
    # The initial observation must be charged in a path coupling.
    assert tv(exact_paths(xs, ws, F(1,2), 0),
              exact_paths(xs, collapsed, F(1,2), 0)) == t
    omitted_initial = 1-(1-t)*(1-F(1,2)*t)
    assert omitted_initial > F(1,2)*t
    # Raising a coordinate can lower the mean of the size-biased draw.
    low = [F(1,100), F(9,10)]
    high = [F(1,10), F(9,10)]
    size_mean = lambda v: sum(x*x for x in v)/sum(v)
    assert all(a <= b for a, b in zip(low, high))
    assert size_mean(low) == F(8101,9100)
    assert size_mean(high) == F(41,50)
    assert size_mean(low) > size_mean(high)
    REPORT['exact_path_and_count_cases'] = cases
    REPORT['initial_draw_counterexample'] = str(omitted_initial)
    REPORT['size_bias_nonmonotonicity'] = [str(size_mean(low)), str(size_mean(high))]
    edge_cases = 0
    for beta in [F(0),F(1,2),F(1)]:
        for n in [0,1,4]:
            for mu,nu,tv_in in [([F(1),F(0)],[F(1),F(0)],F(0)),
                                ([F(0),F(1)],[F(1),F(0)],F(1))]:
                actual = tv(exact_paths(xs[:2],mu,beta,n),exact_paths(xs[:2],nu,beta,n))
                assert actual == 1-(1-tv_in)*(1-beta*tv_in)**n
                edge_cases += 1
    # General overlapping laws: this tests the inequality without the special
    # tail-collapse equality assumption.
    mu,nu = [F(1,5),F(1,2),F(3,10)],[F(2,5),F(1,5),F(2,5)]
    tv_in = sum(abs(u-v) for u,v in zip(mu,nu))/2
    general_cases = 0
    for beta in [F(0),F(1,3),F(1,2),F(1)]:
        for n in range(5):
            actual = tv(exact_paths(xs,mu,beta,n),exact_paths(xs,nu,beta,n))
            assert actual <= 1-(1-tv_in)*(1-beta*tv_in)**n
            general_cases += 1
    REPORT['coupling_t_zero_or_one_edge_cases'] = edge_cases
    REPORT['general_overlapping_coupling_cases'] = general_cases


def m(v):
    return mp.mpf(v.numerator)/v.denominator if isinstance(v, F) else mp.mpf(v)


def root(xs, ws, beta):
    """Positive-support root, bracketed above the largest pole."""
    present = [(m(x), m(w)) for x, w in zip(xs, ws) if w]
    beta = m(beta)
    q = 1-beta
    b = max(x for x, _ in present)
    lo, hi = q*b, b
    for _ in range(220):
        mid = (lo+hi)/2
        value = beta*sum(w*x/(mid-q*x) for x, w in present)
        if value > 1:
            lo = mid
        else:
            hi = mid
    return (lo+hi)/2


def check_roots():
    rng = random.Random(5210504)
    cases = 0
    max_eigen_error = 0.0
    for beta in [F(1,1000000), F(1,100), F(1,10), F(1,2),
                 F(9,10), F(99,100), F(999999,1000000)]:
        q = 1-beta
        a = q/2
        D = q/(1+beta)
        # A singleton tests exact attainment of the root upper bound.
        B = beta/(1-a)
        lam = root([a], [F(1)], beta)
        assert abs(lam-m(a)) < mp.mpf('1e-60')
        assert q-(1-B)*(1-a) == a
        for _ in range(35):
            b = F(rng.randrange(51,100),100)
            c = (a+b)/2
            p = min(F(1,8), D*(1-b)/(8*beta))
            h = min(F(1,8), D*(1-c)/(8*beta))
            xs, ws = [a,c,b], [1-p-h,h,p]
            B = beta*sum(w/(1-x) for x,w in zip(xs,ws))
            assert B < 1
            eta = 1-B
            endpoint = q-eta*(1-b)
            assert endpoint > q*b
            # Exact rational verification of the comparison at the endpoint.
            assert beta*sum(w*x/(endpoint-q*x) for x,w in zip(xs,ws)) <= 1
            lam = root(xs,ws,beta)
            assert m(q*b) < lam <= m(endpoint)+mp.mpf('1e-60')
            zz = [m(beta)*lam*m(w)/(lam-m(q)*m(x)) for x,w in zip(xs,ws)]
            assert abs(sum(zz)-1) < mp.mpf('1e-55')
            assert abs(sum(z*m(x) for z,x in zip(zz,xs))-lam) < mp.mpf('1e-55')
            # Independent finite mean-operator eigenvalue calculation.
            xx, ww = np.array(xs,float), np.array(ws,float)
            A = float(q)*np.diag(xx) + float(beta)*np.outer(xx,ww)
            ev = np.linalg.eigvals(A)
            err = abs(max(ev.real)-float(lam))
            max_eigen_error = max(max_eigen_error,err)
            assert err < 2e-12
            cases += 1
    # Two-type closed formula, including support-reduction edge cases p=0,1.
    two_cases = 0
    for beta,a,b,p in itertools.product([F(1,10),F(1,2),F(9,10)],
                                        [F(1,10),F(1,4)],
                                        [F(1,2),F(9,10)],
                                        [F(0),F(1,100),F(1,3),F(1)]):
        lam = root([a,b],[1-p,p],beta)
        if p == 0:
            closed = m(a)
        elif p == 1:
            closed = m(b)
        else:
            tr = a*(1-beta*p)+b*(1-beta+beta*p)
            closed = (m(tr)+mp.sqrt(m(tr)**2-4*m((1-beta)*a*b)))/2
        assert abs(lam-closed) < mp.mpf('1e-55')
        two_cases += 1
    REPORT['root_inequality_cases'] = cases
    REPORT['two_type_formula_cases'] = two_cases
    REPORT['max_eigenvalue_crosscheck_error'] = max_eigen_error
    boundary_cases = 0
    for beta in [F(1,1000000),F(1,2),F(999999,1000000)]:
        q = 1-beta
        for b in [q*F(999999,1000000),q,(q+1)/2]:
            B = beta/(1-b)
            lam = root([b],[F(1)],beta)
            assert abs(lam-m(b)) < mp.mpf('1e-60')
            assert q-(1-B)*(1-b) == b
            assert (B < 1) == (b < q)
            assert (B == 1) == (b == q)
            boundary_cases += 1
    REPORT['B_near_one_equal_one_above_one_cases'] = boundary_cases


def check_lyapunov():
    rng = random.Random(504521)
    for _ in range(250):
        k = rng.randrange(1,7)
        beta = F(rng.randrange(1,100),100)
        q = 1-beta
        xs = [F(rng.randrange(1,100),100) for _ in range(k)]
        wi = [rng.randrange(1,20) for _ in range(k)]
        zi = [rng.randrange(1,20) for _ in range(k)]
        ws = [F(w,sum(wi)) for w in wi]
        zs = [F(z,sum(zi)) for z in zi]
        s = sum(x*z for x,z in zip(xs,zs))
        g = [beta*w/z+q*x/s for x,w,z in zip(xs,ws,zs)]
        drift = [beta*w+q*x*z/s-z for x,w,z in zip(xs,ws,zs)]
        assert sum(z*gi for z,gi in zip(zs,g)) == 1
        assert all(f == z*(gi-1) for f,z,gi in zip(drift,zs,g))
        assert sum(gi*f for gi,f in zip(g,drift)) == sum(z*(gi-1)**2 for z,gi in zip(zs,g))
        v = [F(rng.randrange(-5,6)) for _ in range(k)]
        if not any(v):
            v[0] = F(1)
        hessian = -beta*sum(w*vi*vi/(z*z) for w,vi,z in zip(ws,v,zs))
        hessian -= q*sum(x*vi for x,vi in zip(xs,v))**2/(s*s)
        assert hessian < 0
    REPORT['rational_lyapunov_cases'] = 250


def check_budgets():
    # These n_i are arbitrary stress-test integers, NOT certified convergence times.
    # The theorem's budgets hold for ANY earlier n_i. Exact rational arithmetic.
    reports = []
    for beta in [F(1,1000000),F(1,100),F(1,2),F(99,100),F(999999,1000000)]:
        q = 1-beta
        a = q/2
        D = q/(1+beta)
        ns, ps = [], []
        for j in range(1,41):
            b = 1-F(1,2**j)
            candidates = [F(1,2**(j+1)), D*F(1,2**j)*(1-b)/(2*beta)]
            candidates += [F(1,2**(j-i))*F(1,2**(i+3))/(ns[i-1]+1)
                           for i in range(1,j)]
            p = min(candidates)
            assert p > 0
            ps.append(p)
            ns.append(10**(j+2)+j)
            B = beta*((1-sum(ps))/(1-a)+sum(p/(F(1,2**i)) for i,p in enumerate(ps,1)))
            assert B <= 1-D/2
            assert sum(ps) <= F(1,2)
        for i in range(1,40):
            tail_partial = sum(ps[i:])
            # Unbuilt terms can use the remaining geometric budget exactly.
            tail_remainder_cap = F(1,2**(40-i))*F(1,2**(i+3))/(ns[i-1]+1)
            assert tail_partial + tail_remainder_cap <= F(1,2**(i+3))/(ns[i-1]+1)
            error_bound = (1+beta*ns[i-1])*(tail_partial+tail_remainder_cap)
            assert error_bound <= F(1,2**(i+3))
        reports.append({'beta':str(beta), 'stages':40, 'base_mass_lower_bound':'1/2'})
    assert sum(F(2,2**(j+3)) for j in range(1,100)) < F(1,4)
    REPORT['tail_budget_stress_tests'] = reports


def prefix_experiment():
    beta, a, b, p = 0.5, 0.25, 0.5, 1/12
    lam = float((mp.mpf(49)+mp.sqrt(97))/192)
    d = 0.5-lam
    # Distribution indexed by initial type and number of high observations.
    dist = np.zeros((2,2))
    dist[0,0],dist[1,1] = 1-p,p
    rows = []
    for n in range(1,4097):
        N = n  # number of observations before adding X_n
        kk = np.arange(N+1)
        ph = beta*p+(1-beta)*b*kk/(a*(N-kk)+b*kk)
        nxt = np.zeros((2,N+2))
        nxt[:,:-1] += dist*(1-ph)
        nxt[:,1:] += dist*ph
        dist = nxt
        if n in [64,256,1024,4096]:
            k = np.arange(n+2)
            sums = a*(n+1)+(b-a)*k
            means = np.vstack([(sums-a)/n,(sums-b)/n])
            expectation = float(np.sum(dist*means))
            variance = float(np.sum(dist*(means-expectation)**2))
            close = float(np.sum(dist*(np.abs(means-lam) <= d/4)))
            assert abs(dist.sum()-1) < 1e-11
            rows.append({'n':n,'E_sample_mean':expectation,'sd_sample_mean':math.sqrt(variance),
                         'P_abs_error_at_most_d_over_4':close})
    REPORT['finite_prefix_experiment'] = {'beta':beta,'support':[a,b],'weights':[1-p,p],
        'lambda':lam,'d':d,'delta_lower_bound':1/12,'rows':rows,
        'warning':'Floating-point finite-prefix illustration, not a simulation of the infinite counterexample or an asymptotic proof.'}


def rigorous_first_stage():
    """A rigorous finite certificate for n_1=576 with prescribed r_n=sqrt(n).

    Every stored integer/2**128 is a lower bound on a state probability.
    Integer floor division makes the certificate independent of floating point.
    """
    n, bits = 576, 128
    scale = 2**bits
    # Rational enclosure of sqrt(97), hence of lambda=(49+sqrt(97))/192.
    dec = 10**40
    sr = math.isqrt(97*dec*dec)
    lo = (F(49)+F(sr,dec))/192
    hi = (F(49)+F(sr+1,dec))/192
    assert lo < hi
    assert (192*lo-49)**2 <= 97 < (192*hi-49)**2
    L, U = F(3,2)*hi-F(1,4), lo/2+F(1,4)
    dist = [[scale*11//12,0],[0,scale//12]]
    for N in range(1,n+1):
        nxt = [[0]*(N+2) for _ in range(2)]
        for initial in range(2):
            for k, v in enumerate(dist[initial]):
                den = 24*(N+k)
                nxt[initial][k] += v*(23*N-k)//den
                nxt[initial][k+1] += v*(N+25*k)//den
        dist = nxt
    event = 0
    for initial in range(2):
        for k,v in enumerate(dist[initial]):
            mean = F(1,4)+F(k-initial,4*n)
            if L <= mean <= U:
                event += v
    lower = F(event,scale)
    total = F(sum(map(sum,dist)),scale)
    error_cap = F(2+2*n*(n+3),scale)
    assert 1-error_cap <= total <= 1
    assert lower >= F(15,16)
    assert F(n,12) == 2*math.isqrt(n)  # n*delta_1 >= 2*r_n
    REPORT['rigorous_first_stage'] = {
        'prescribed_rate':'sqrt(n)', 'n_1':n, 'p_1':'1/12',
        'lambda_exact':'(49+sqrt(97))/192',
        'concentration_event':'abs(sample_mean-lambda_1) <= (1/2-lambda_1)/2',
        'probability_lower_bound_exact':str(lower),
        'probability_lower_bound_decimal':str(mp.mpf(event)/scale),
        'required_probability':'15/16',
        'total_probability_rounding_error_upper_bound':str(error_cap),
        'method':'integer floor DP at denominator 2**128; rational square-root enclosure'}


def main():
    start = time.monotonic()
    for fn in [check_exact,check_roots,check_lyapunov,check_budgets,prefix_experiment,rigorous_first_stage]:
        fn()
        print(fn.__name__+': PASS',flush=True)
        (OUT/'results.partial.json').write_text(json.dumps(REPORT,indent=2)+'\n')
    REPORT['status'] = 'ALL_IMPLEMENTED_CHECKS_PASSED'
    REPORT['elapsed_seconds'] = round(time.monotonic()-start,3)
    (OUT/'results.json').write_text(json.dumps(REPORT,indent=2)+'\n')
    print(json.dumps(REPORT,indent=2))


if __name__ == '__main__':
    main()
