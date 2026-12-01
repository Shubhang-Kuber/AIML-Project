"""Stage 8: run M1 (Phase-1 algorithm in the Phase-2 framework) on the Phase 1 8-column data at
eps=2, seed 0, and put it next to the Phase 1 row. NOT directly comparable: Phase 1 used the
add/remove convention with scale K/eps (K=28); Phase 2 uses replace-one with scale 2K/eps."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import OneHotEncoder

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
from methods import fixed_all_pairs
from evaluate_p2 import fidelity
from prepare_adult import KEEP, DOMAIN


def main(gens=300):
    R = pd.read_csv(ROOT / "data" / "adult_train_enc.csv")[KEEP].to_numpy()
    T = pd.read_csv(ROOT / "data" / "adult_test_enc.csv")[KEEP].to_numpy()
    S, acc, info, sel = fixed_all_pairs(R, DOMAIN, 2.0, 0, gens)  # Phase 1 default gens=300
    acc.check(2.0)
    f = fidelity(S, R, DOMAIN, sel)
    feats = list(range(len(DOMAIN) - 1))
    enc = OneHotEncoder(categories=[list(range(DOMAIN[c])) for c in feats], handle_unknown="ignore")
    clf = LogisticRegression(max_iter=1000).fit(enc.fit_transform(S[:, feats]), S[:, -1])
    p = clf.predict(enc.transform(T[:, feats]))
    p1 = pd.read_csv(ROOT / "results" / "results.csv")
    p1 = p1[p1["eps"].astype(str) == "2.0"].iloc[0]
    out = pd.DataFrame([
        {"row": "Phase 1 (add/remove, scale K/eps, K=28, 2-way only)", "eps": 2.0,
         "fidelity_tv": float(p1["fidelity_tv"]), "acc": float(p1["acc"]), "f1": float(p1["f1"])},
        {"row": "Phase 2 M1 (replace-one, scale 2K/eps, K=36, 1+2-way)", "eps": 2.0,
         "fidelity_tv": f["tv_2way"], "acc": accuracy_score(T[:, -1], p),
         "f1": f1_score(T[:, -1], p)}])
    out.to_csv(HERE / "results" / "continuity.csv", index=False, encoding="utf-8")
    print(out.to_string(index=False))
    return out


if __name__ == "__main__":
    main()
