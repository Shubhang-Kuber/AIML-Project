"""Stage 5: evaluation. Real data is used here only to MEASURE how good the output is; none of
this feeds back into synthesis, so it has no bearing on the DP guarantee."""
import itertools
import sys
import warnings
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import OneHotEncoder

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dp_core import marginal_counts
from prepare_adult_wide import DOMAIN_WIDE, RACE, SEX, INCOME

WHITE = 4  # race code of "White" (sorted race names: ..., White is last)
CLFS = ["LR", "RF", "HGB"]
LOG = []  # logged oddities (e.g. constant synthetic target)


def _frac(D, cols, domain):
    return marginal_counts(D, cols, domain) / len(D)


def tv(p, q):
    return 0.5 * float(np.abs(p - q).sum())


def fidelity(S, R, domain, selected=()):
    d = len(domain)
    one = np.mean([tv(_frac(S, (c,), domain), _frac(R, (c,), domain)) for c in range(d)])
    pairs = list(itertools.combinations(range(d), 2))
    t2 = {p: tv(_frac(S, p, domain), _frac(R, p, domain)) for p in pairs}
    sel = set(map(tuple, selected))
    a = [t2[p] for p in pairs if p in sel]
    b = [t2[p] for p in pairs if p not in sel]
    return {"tv_1way": float(one), "tv_2way": float(np.mean(list(t2.values()))),
            "tv_2way_selected": float(np.mean(a)) if a else np.nan,
            "tv_2way_unselected": float(np.mean(b)) if b else np.nan}


def _make_clf(name):
    if name == "LR":
        return LogisticRegression(max_iter=1000)
    if name == "RF":
        return RandomForestClassifier(n_estimators=100, max_depth=12, random_state=0, n_jobs=1)
    return HistGradientBoostingClassifier(random_state=0)


def _gap(yhat, y, g):
    """Return (demographic parity diff, equalized-odds diff) for binary group indicator g."""
    a, b = g == 0, g == 1
    dp = abs(yhat[a].mean() - yhat[b].mean())
    def rate(mask, lab):
        s = mask & (y == lab)
        return yhat[s].mean() if s.any() else np.nan
    tpr = abs(rate(a, 1) - rate(b, 1))
    fpr = abs(rate(a, 0) - rate(b, 0))
    return float(dp), float(np.nanmax([tpr, fpr]))


def utility_fairness(train, test, domain, tag="S"):
    """TSTR: fit on `train`, evaluate on real `test`. Returns flat dict of metrics."""
    d = len(domain)
    feats = [c for c in range(d) if c != INCOME]
    enc = OneHotEncoder(categories=[list(range(domain[c])) for c in feats], handle_unknown="ignore", sparse_output=False)
    Xtr = enc.fit_transform(train[:, feats].astype(int))
    Xte = enc.transform(test[:, feats].astype(int))
    ytr, yte = train[:, INCOME].astype(int), test[:, INCOME].astype(int)
    sex = test[:, SEX].astype(int)
    race = (test[:, RACE] == WHITE).astype(int)  # 1 = White, 0 = non-White
    out = {}
    for name in CLFS:
        keys = ["acc", "f1", "auc", "sex_dp", "sex_eo", "race_dp", "race_eo"]
        if len(np.unique(ytr)) < 2:
            LOG.append(f"{tag}: constant synthetic target; {name} metrics set to NaN")
            for k in keys:
                out[f"{name}_{k}"] = np.nan
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            clf = _make_clf(name).fit(Xtr, ytr)
        yh = clf.predict(Xte)
        pr = clf.predict_proba(Xte)[:, 1]
        out[f"{name}_acc"] = accuracy_score(yte, yh)
        out[f"{name}_f1"] = f1_score(yte, yh, pos_label=1)
        out[f"{name}_auc"] = roc_auc_score(yte, pr)
        out[f"{name}_sex_dp"], out[f"{name}_sex_eo"] = _gap(yh, yte, sex)
        out[f"{name}_race_dp"], out[f"{name}_race_eo"] = _gap(yh, yte, race)
    return out


def test_base_rate_gaps(test):
    y = test[:, INCOME]
    sex, white = test[:, SEX], (test[:, RACE] == WHITE).astype(int)
    return {"real_sex_base_gap": float(abs(y[sex == 0].mean() - y[sex == 1].mean())),
            "real_race_base_gap": float(abs(y[white == 0].mean() - y[white == 1].mean()))}


def group_fidelity(S, R, domain):
    """Mean over columns (excluding the grouping column itself) of TV between within-group
    1-way marginals of S and R, for Female (sex=0) and non-White (race!=White)."""
    out = {}
    for name, col, sel in [("female", SEX, lambda D: D[:, SEX] == 0),
                           ("nonwhite", RACE, lambda D: D[:, RACE] != WHITE)]:
        s, r = S[sel(S)], R[sel(R)]
        if len(s) == 0:
            out[f"group_tv_{name}"] = np.nan
            continue
        out[f"group_tv_{name}"] = float(np.mean([tv(_frac(s, (c,), domain), _frac(r, (c,), domain))
                                                 for c in range(len(domain)) if c != col]))
    return out


def mia_auc(S, R, T, seed, k=1000):
    """Distance-to-closest-record attack: score = -(min Hamming distance to S). Sanity check
    only: AUC near 0.5 means no membership signal for THIS attack; it proves nothing."""
    rng = np.random.default_rng(10_000 + seed)
    mem = R[rng.choice(len(R), k, replace=False)]
    non = T[rng.choice(len(T), k, replace=False)]
    Q = np.vstack([mem, non]).astype(np.int8)
    S8 = S.astype(np.int8)
    mind = np.empty(len(Q))
    for i in range(0, len(Q), 250):  # chunked to bound memory
        mind[i:i + 250] = (Q[i:i + 250, None, :] != S8[None, :, :]).sum(2).min(1)
    y = np.r_[np.ones(k), np.zeros(k)]
    return float(roc_auc_score(y, -mind))


def evaluate_all(S, R, T, selected, seed, domain=DOMAIN_WIDE, tag="S"):
    out = {}
    out.update(fidelity(S, R, domain, selected))
    out.update(utility_fairness(S, T, domain, tag))
    out.update(group_fidelity(S, R, domain))
    out["mia_auc"] = mia_auc(S, R, T, seed)
    return out
