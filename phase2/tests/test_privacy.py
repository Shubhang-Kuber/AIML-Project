"""Privacy-critical tests. Run: python -m pytest phase2\\tests -q"""
import ast
import inspect
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

P2 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P2))
import dp_core
import ga_engine
import methods
from dp_core import (Accountant, marginal_counts, laplace_measure, exp_mech_select, postprocess)
from prepare_adult_wide import DOMAIN_WIDE

TINY_DOM = [3, 2, 4, 2]


def _neighbour(D, rng, domain):
    """Replace one record by a random record (bounded-DP neighbour)."""
    E = D.copy()
    i = rng.integers(len(D))
    E[i] = [rng.integers(k) for k in domain]
    return E


def test_a_sensitivity():
    rng = np.random.default_rng(0)
    D = np.stack([rng.integers(k, size=60) for k in TINY_DOM], axis=1)
    cols = [(0,), (1,), (0, 1), (1, 2), (2, 3), (0, 3)]
    S = np.stack([rng.integers(k, size=100) for k in TINY_DOM], axis=1)  # fixed synthetic set
    for _ in range(200):
        E = _neighbour(D, rng, TINY_DOM)
        tot = 0
        for c in cols:
            d1 = np.abs(marginal_counts(D, c, TINY_DOM) - marginal_counts(E, c, TINY_DOM)).sum()
            assert d1 <= 2
            tot += d1
            u = lambda X: np.abs(marginal_counts(X, c, TINY_DOM)
                                 - marginal_counts(S, c, TINY_DOM) * (len(X) / len(S))).sum()
            assert abs(u(D) - u(E)) <= 2 + 1e-9
        assert tot <= 2 * len(cols)


def test_b_laplace_std():
    rng = np.random.default_rng(1)
    counts = np.full(200_000, 1e9)  # huge counts: clipping/rescale cannot distort the noise
    out, b = laplace_measure(counts, eps=1.0, K=3, rng=rng)
    assert b == pytest.approx(6.0)
    noise = out - counts
    assert noise.std() == pytest.approx(np.sqrt(2) * b, rel=0.05)


def _small():
    R = pd.read_csv(P2 / "data" / "adult_wide_train.csv").to_numpy()
    return R[:3000]


def _run(fn, eps=1.0, seed=0):
    # gens=120 is the smallest budget that satisfies the polish >= gens/3 rule for T=26
    return fn(_small(), DOMAIN_WIDE, eps, seed, 120, m=100, pop=6)


@pytest.mark.parametrize("name", ["M0", "M1", "M2", "M3"])
def test_c_accountant(name):
    S, acc, info, sel = _run(methods.METHODS[name])
    assert abs(acc.total - 1.0) <= 1e-9
    acc.check(1.0)


def test_c_adaptive_never_exceeds():
    for name in ("M2", "M3"):
        _, acc, _, _ = _run(methods.METHODS[name], eps=0.37, seed=3)
        assert acc.total <= 0.37 + 1e-9


def test_d_ga_isolation():
    params = set(inspect.signature(ga_engine.evolve).parameters)
    assert params == {"measurements", "domain", "n", "m", "pop", "elites", "gens", "mut_cells", "rng",
                      "fairness", "init_pop", "patience"}
    tree = ast.parse((P2 / "ga_engine.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(a.name.split(".")[0] != "pandas" for a in node.names)
        if isinstance(node, ast.ImportFrom):
            assert (node.module or "").split(".")[0] != "pandas"
        if isinstance(node, ast.Call):
            f = node.func
            name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
            assert name not in ("read_csv", "open", "loadtxt", "genfromtxt", "read_table")


def test_e_exp_mech():
    rng = np.random.default_rng(2)
    sc = np.array([1.0, 5.0, 3.0, 2.0])
    assert all(exp_mech_select(sc, 1e9, 2.0, rng) == 1 for _ in range(50))
    picks = np.bincount([exp_mech_select(sc, 1e-9, 2.0, rng) for _ in range(4000)], minlength=4)
    chi2 = ((picks - 1000) ** 2 / 1000).sum()
    assert chi2 < 16.3  # chi-square, 3 dof, p ~ 0.001 (loose on purpose)
    # exclusion is honoured
    assert exp_mech_select(sc, 1e9, 2.0, rng, exclude=[1]) == 2


def test_f_wide_csvs():
    for name in ("train", "test"):
        df = pd.read_csv(P2 / "data" / f"adult_wide_{name}.csv")
        assert df.shape[1] == 13 and not df.isna().any().any()
        assert all(df.iloc[:, i].max() < d and df.iloc[:, i].min() >= 0 for i, d in enumerate(DOMAIN_WIDE))


@pytest.mark.parametrize("name", ["M1", "M2", "M3"])
def test_g_determinism(name):
    a = _run(methods.METHODS[name])[0]
    b = _run(methods.METHODS[name])[0]
    assert np.array_equal(a, b)


def test_h_postprocess():
    rng = np.random.default_rng(4)
    for _ in range(50):
        c = rng.laplace(0, 5, size=12) + rng.integers(0, 4, 12)
        p = postprocess(c, 1234)
        assert (p >= 0).all() and p.sum() == pytest.approx(1234)
    z = postprocess(np.array([-1.0, -2.0, 0.0]), 30)
    assert z == pytest.approx([10, 10, 10])  # all-zero after clipping -> uniform
