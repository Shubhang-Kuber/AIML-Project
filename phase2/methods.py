"""Stage 4: the four synthesis methods. Each returns (synthetic, accountant, info, selected_pairs).
Real data enters ONLY through marginal_counts -> laplace_measure / exp_mech_select. The GA gets
Measurements + domain + n only."""
import itertools
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dp_core import (Accountant, Measurements, marginal_counts, laplace_measure,
                     exp_mech_select)
from ga_engine import evolve, FairnessSpec, _sample_cols, _cdfs

# Fixed a priori (never tuned on real test data)
M, POP, ELITES, MUT, DELTA = 2000, 20, 2, 20, 1.0
PROT = (7, 6)   # sex, race column indices in the 13-column wide data
TARGET = 12     # income


def _pairs(d):
    return list(itertools.combinations(range(d), 2))


def _measure_set(real, domain, sets, eps, rng, acc, label, meas):
    """Release len(sets) marginals JOINTLY with total budget eps: scale 2K/eps each."""
    K = len(sets)
    acc.spend(eps, f"{label}(K={K})")
    for cols in sets:
        cnt, b = laplace_measure(marginal_counts(real, cols, domain), eps, K, rng)
        meas.add(cols, cnt, b)


def _fair(delta, prot, target):
    return FairnessSpec(delta=delta, groups=prot, target=target) if delta and delta > 0 else None


def independent(real, domain, eps, seed, gens, m=M, **kw):
    """M0: 13 one-way marginals, sample each column independently (no GA, no 2-way structure)."""
    rng = np.random.default_rng(seed)
    d, acc, meas = len(domain), Accountant(), Measurements()
    t0 = time.time()
    _measure_set(real, domain, [(c,) for c in range(d)], eps, rng, acc, "1way", meas)
    cdf = _cdfs(meas, domain)
    S = np.empty((m, d), dtype=np.int8)
    for c in range(d):
        S[:, c] = (rng.random(m)[:, None] > cdf[c]).sum(1)
    return S, acc, {"history": [], "seconds": time.time() - t0, "gens_run": 0}, []


def fixed_all_pairs(real, domain, eps, seed, gens, m=M, pop=POP, elites=ELITES, mut=MUT, **kw):
    """M1: Phase-1 algorithm in this framework: all 1-way + all 2-way, K=d+C(d,2), then GA."""
    rng = np.random.default_rng(seed)
    d, acc, meas = len(domain), Accountant(), Measurements()
    t0 = time.time()
    prs = _pairs(d)
    _measure_set(real, domain, [(c,) for c in range(d)] + prs, eps, rng, acc, "all", meas)
    # patience disabled so every method runs exactly `gens` generations (equal compute)
    best, _, hist = evolve(meas, domain, len(real), m, pop, elites, gens, mut, rng, None,
                           patience=10**9)
    return best, acc, {"history": hist, "seconds": time.time() - t0, "gens_run": len(hist) - 1}, prs


def _adaptive(real, domain, eps, seed, gens, delta, m=M, pop=POP, elites=ELITES, mut=MUT,
              rounds=None, prot=PROT, target=TARGET, **kw):
    rng = np.random.default_rng(seed)
    d, n, acc, meas = len(domain), len(real), Accountant(), Measurements()
    t0 = time.time()
    T = 2 * d if rounds is None else rounds
    fair = _fair(delta, prot, target)
    forced = [tuple(sorted((g, target))) for g in prot]
    # Round 0: 20% of eps for the 1-ways + forced protected pairs (K = d + 2).
    _measure_set(real, domain, [(c,) for c in range(d)] + forced, 0.2 * eps, rng, acc, "init", meas)
    eps_r = 0.8 * eps / T
    g_r = max(3, gens // (2 * T))
    polish = gens - T * g_r
    assert polish >= gens / 3, f"polish {polish} < gens/3"
    pop_list, hist, selected = None, [], list(forced)
    cand = [p for p in _pairs(d) if p not in forced]
    best = None
    for r in range(T):
        best, pop_list, h = evolve(meas, domain, n, m, pop, elites, g_r, mut, rng, fair,
                                   init_pop=pop_list, patience=10**9)
        hist += h if r == 0 else h[1:]
        # Score = L1 between REAL marginal counts and the current synthetic one (scaled to n).
        # Replacing one real record changes the real counts by L1 <= 2, so sensitivity = 2.
        u = [np.abs(marginal_counts(real, p, domain)
                    - marginal_counts(best, p, domain) * (n / len(best))).sum() for p in cand]
        acc.spend(eps_r / 2, f"select{r}")
        i = exp_mech_select(u, eps_r / 2, 2.0, rng)
        p = cand.pop(i)  # chosen pair leaves the candidate set (depends only on released output)
        selected.append(p)
        _measure_set(real, domain, [p], eps_r / 2, rng, acc, f"measure{r}", meas)
    best, pop_list, h = evolve(meas, domain, n, m, pop, elites, polish, mut, rng, fair,
                               init_pop=pop_list, patience=10**9)
    hist += h[1:]
    acc.check(eps)
    return best, acc, {"history": hist, "seconds": time.time() - t0, "gens_run": len(hist) - 1,
                       "T": T}, selected


def adaptive(real, domain, eps, seed, gens, **kw):
    """M2: adaptive pair selection (exp. mechanism) with the plain marginal-L1 fitness."""
    kw.pop("delta", None)
    return _adaptive(real, domain, eps, seed, gens, delta=0.0, **kw)


def adaptive_fair(real, domain, eps, seed, gens, delta=DELTA, **kw):
    """M3: M2 + fairness penalty. Same measurements as M2 (forced pairs in both)."""
    return _adaptive(real, domain, eps, seed, gens, delta=delta, **kw)


METHODS = {"M0": independent, "M1": fixed_all_pairs, "M2": adaptive, "M3": adaptive_fair}
NAMES = {"M0": "independent", "M1": "fixed_all_pairs", "M2": "adaptive", "M3": "adaptive_fair"}
