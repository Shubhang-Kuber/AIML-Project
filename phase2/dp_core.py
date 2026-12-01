"""Stage 2: DP primitives.

PRIVACY CONVENTION: pure eps-DP under BOUNDED DP (replace-one neighbours; n is public).
Replacing one record moves one unit of count out of one cell and into another cell of every
marginal histogram, so one marginal's count histogram has L1 sensitivity 2. K marginals released
jointly have L1 sensitivity 2K, so each gets Laplace noise of scale 2K/eps.
Only the functions in this file (and the selection/measure calls in methods.py) read real data.
"""
from dataclasses import dataclass, field

import numpy as np


class Accountant:
    """Sequential composition: the total of all spent eps must not exceed the budget."""

    def __init__(self):
        self.log = []

    def spend(self, eps, label):
        assert eps >= 0
        self.log.append((label, float(eps)))

    @property
    def total(self):
        return float(sum(e for _, e in self.log))

    def check(self, eps_total):
        assert self.total <= eps_total + 1e-9, f"overspent: {self.total} > {eps_total}"


def marginal_counts(D, cols, domain):
    """Count histogram of columns `cols`. bincount on a flat index (np.add.at is ~50x slower)."""
    idx = np.zeros(len(D), dtype=np.int64)
    size = 1
    for c in cols:
        idx = idx * domain[c] + D[:, c]
        size *= domain[c]
    return np.bincount(idx, minlength=size)


def postprocess(counts, n):
    """Clip negatives and rescale to the PUBLIC n; all-zero -> uniform. Pure post-processing."""
    c = np.clip(np.asarray(counts, dtype=float), 0, None)
    s = c.sum()
    if s <= 0:
        return np.full(len(c), n / len(c))
    return c * (n / s)


def laplace_measure(counts, eps, K, rng):
    """Release one of K jointly-released marginals. Scale = 2K/eps (sensitivity 2K, see top).
    Returns (post-processed counts, noise scale b). b is public (it depends only on eps, K), so the
    GA may use it for precision weighting without any extra privacy cost."""
    scale = 2.0 * K / eps
    noisy = counts + rng.laplace(0.0, scale, size=len(counts))
    return postprocess(noisy, int(counts.sum())), scale


def exp_mech_select(scores, eps, sensitivity, rng, exclude=()):
    """Exponential mechanism via Gumbel-max: argmax(eps*score/(2*sens) + Gumbel) samples
    index i with prob proportional to exp(eps*score_i/(2*sens)); this is eps-DP."""
    scores = np.asarray(scores, dtype=float)
    logits = eps * scores / (2.0 * sensitivity)
    g = rng.gumbel(size=len(scores))
    z = logits + g
    for i in exclude:
        z[i] = -np.inf  # exclusion depends only on past (private) choices, so it is post-processing
    return int(np.argmax(z))


@dataclass
class Measurements:
    """All the GA ever sees: (cols, noisy post-processed counts, noise scale b) per marginal."""
    items: list = field(default_factory=list)  # list of (cols tuple, counts ndarray, scale float)

    def add(self, cols, counts, scale):
        self.items.append((tuple(cols), np.asarray(counts, dtype=float), float(scale)))

    def find(self, cols):
        for c, cnt, b in self.items:
            if c == tuple(cols):
                return cnt
        return None

    def __len__(self):
        return len(self.items)
