"""Stage 3: GA engine. It receives ONLY Measurements + domain + n (never real data).
Everything here is post-processing of already-released noisy marginals, so it costs no privacy.
(test_privacy.py statically checks this file does not import pandas or read CSVs.)"""
from dataclasses import dataclass

import numpy as np


@dataclass
class FairnessSpec:
    delta: float = 1.0
    groups: tuple = (7, 6)   # protected columns: sex, race
    target: int = 12         # income column


class _Objective:
    """Vectorised fitness: ONE bincount over all measured marginals (1-way cols use a dummy
    zero column of domain 1, so every marginal is treated as a pair)."""

    def __init__(self, meas, domain, n, fairness):
        d = len(domain)
        self.d, self.domain = d, np.asarray(domain)
        dom_aug = np.append(self.domain, 1)
        a, b, sizes, tgt, w = [], [], [], [], []
        bmin = min(s for _, _, s in meas.items)
        self.pos = {}
        off = 0
        offs = []
        for cols, cnt, s in meas.items:
            ca = cols[0]
            cb = cols[1] if len(cols) == 2 else d
            assert len(cols) in (1, 2)
            a.append(ca); b.append(cb)
            offs.append(off)
            self.pos[cols] = (off, len(cnt))
            tgt.append(cnt / n)
            w.append(np.full(len(cnt), bmin / s))  # precision weighting: noisier -> smaller weight
            off += len(cnt)
        self.a, self.b = np.array(a), np.array(b)
        self.sb = dom_aug[self.b]
        self.off = np.array(offs)
        self.total = off
        self.tgt = np.concatenate(tgt)
        self.w = np.concatenate(w)
        self.fair = None
        if fairness is not None and fairness.delta > 0:
            self.fair = fairness
            self.fq = []
            for g in fairness.groups:
                key = tuple(sorted((g, fairness.target)))
                if key not in self.pos:
                    raise ValueError(f"fairness term needs the ({g},{fairness.target}) marginal "
                                     "to be measured, but it is not in the Measurements")
                assert key == (g, fairness.target)
                o, ln = self.pos[key]
                t = self.tgt[o:o + ln].reshape(self.domain[g], 2)
                self.fq.append((o, ln, g, t[:, 1] / np.maximum(t.sum(1), 1e-12)))

    def __call__(self, X):
        Xa = np.concatenate([X.astype(np.int64), np.zeros((len(X), 1), np.int64)], axis=1)
        flat = Xa[:, self.a] * self.sb + Xa[:, self.b] + self.off
        c = np.bincount(flat.ravel(), minlength=self.total) / len(X)
        f = float((self.w * np.abs(c - self.tgt)).sum())
        if self.fair is not None:
            pen = 0.0
            for o, ln, g, q in self.fq:
                t = c[o:o + ln].reshape(self.domain[g], 2)
                p = t[:, 1] / np.maximum(t.sum(1), 1e-12)
                # UNWEIGHTED over groups so a small group counts as much as a large one.
                pen += np.abs(p - q).sum()
            f += self.fair.delta * pen
        return f


def _cdfs(meas, domain):
    d = len(domain)
    cdf = np.ones((d, max(domain)))
    for c in range(d):
        cnt = meas.find((c,))
        if cnt is None:
            raise ValueError(f"1-way marginal of column {c} is required for init/mutation")
        cdf[c, :domain[c]] = np.cumsum(cnt / cnt.sum())
        cdf[c, domain[c] - 1] = 1.0
    return cdf


def _sample_cols(cdf, cols, rng):
    u = rng.random(len(cols))
    return (u[:, None] > cdf[cols]).sum(1)


def evolve(measurements, domain, n, m, pop, elites, gens, mut_cells, rng, fairness=None,
           init_pop=None, patience=50):
    """Returns (best individual, final population list, history of best fitness per generation)."""
    d = len(domain)
    obj = _Objective(measurements, domain, n, fairness)
    cdf = _cdfs(measurements, domain)  # noisy 1-way marginals: init + mutation proposal
    if init_pop is None:
        P = []
        for _ in range(pop):
            X = np.empty((m, d), dtype=np.int8)
            for c in range(d):
                X[:, c] = (rng.random(m)[:, None] > cdf[c]).sum(1)
            P.append(X)
    else:
        P = [x.copy() for x in init_pop]
    F = np.array([obj(x) for x in P])  # cached; children only are re-scored later
    hist, best_f, stale = [float(F.min())], float(F.min()), 0
    for _ in range(gens):
        order = np.argsort(F)
        newP = [P[i] for i in order[:elites]]
        newF = [F[i] for i in order[:elites]]
        for _c in range(pop - elites):
            # tournament selection, size 3
            t1, t2 = rng.integers(0, len(P), 3), rng.integers(0, len(P), 3)
            a, b = t1[np.argmin(F[t1])], t2[np.argmin(F[t2])]
            mask = rng.random(m) < 0.5  # row-wise uniform crossover
            child = np.where(mask[:, None], P[a], P[b]).astype(np.int8)
            rows = rng.integers(0, m, mut_cells)
            cols = rng.integers(0, d, mut_cells)
            child[rows, cols] = _sample_cols(cdf, cols, rng)  # resample from noisy 1-way
            newP.append(child)
            newF.append(obj(child))
        P, F = newP, np.array(newF)
        cur = float(F.min())
        hist.append(cur)
        if cur < best_f - 1e-12:
            best_f, stale = cur, 0
        else:
            stale += 1
            if stale >= patience:
                break
    return P[int(np.argmin(F))].copy(), P, hist
