"""Diagnostic (NOT a private release): is the GA or the DP noise the bottleneck?
Runs M1 with eps=1e6 (noise ~ 0, so NOT private; used only to isolate optimizer error) at the
two fixed generation budgets, and scores a plain random 2000-row subsample of the real data as
the sampling floor for m=2000. Output: results\\optimizer_limit.csv (1 seed)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from methods import fixed_all_pairs
from evaluate_p2 import fidelity, utility_fairness
from prepare_adult_wide import DOMAIN_WIDE


def main():
    R = pd.read_csv(HERE / "data" / "adult_wide_train.csv").to_numpy()
    T = pd.read_csv(HERE / "data" / "adult_wide_test.csv").to_numpy()
    rows = []
    sub = R[np.random.default_rng(0).choice(len(R), 2000, replace=False)]
    rows.append({"what": "real random 2000-row subsample (sampling floor)", "gens": 0,
                 "tv_2way": fidelity(sub, R, DOMAIN_WIDE)["tv_2way"],
                 "LR_f1": utility_fairness(sub, T, DOMAIN_WIDE)["LR_f1"], "fit_first": np.nan, "fit_last": np.nan})
    for g in (200, 400):
        S, acc, info, sel = fixed_all_pairs(R, DOMAIN_WIDE, 1e6, 0, g)
        h = info["history"]
        rows.append({"what": "M1 with ~zero noise (eps=1e6, NOT private)", "gens": g,
                     "tv_2way": fidelity(S, R, DOMAIN_WIDE)["tv_2way"],
                     "LR_f1": utility_fairness(S, T, DOMAIN_WIDE)["LR_f1"], "fit_first": h[0], "fit_last": h[-1]})
    out = pd.DataFrame(rows)
    out.to_csv(HERE / "results" / "optimizer_limit.csv", index=False, encoding="utf-8")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
