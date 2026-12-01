"""Live demo (no arguments, no interactivity, ~1 min): eps=2, seed 0, gens=150, methods M0-M3.
Prints an ASCII table, saves results\\demo_table.csv, and echoes the saved headline summary."""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from methods import METHODS, NAMES
import evaluate_p2 as ev
from prepare_adult_wide import DOMAIN_WIDE

EPS, SEED, GENS = 2.0, 0, 150


def main():
    t0 = time.time()
    R = pd.read_csv(HERE / "data" / "adult_wide_train.csv").to_numpy()
    T = pd.read_csv(HERE / "data" / "adult_wide_test.csv").to_numpy()
    rows = []
    for mk, fn in METHODS.items():
        print(f"running {mk} {NAMES[mk]} ...", flush=True)
        S, acc, info, sel = fn(R, DOMAIN_WIDE, EPS, SEED, GENS)
        acc.check(EPS)
        r = ev.evaluate_all(S, R, T, sel, SEED, tag=mk)
        rows.append({"method": f"{mk} {NAMES[mk]}", "eps_spent": round(acc.total, 6),
                     "tv_2way": r["tv_2way"], "LR_f1": r["LR_f1"], "sex_dp_gap": r["LR_sex_dp"],
                     "mia_auc": r["mia_auc"]})
    df = pd.DataFrame(rows)
    (HERE / "results").mkdir(exist_ok=True)
    df.to_csv(HERE / "results" / "demo_table.csv", index=False, encoding="utf-8")
    print(f"\nDemo: eps={EPS:g}, seed={SEED}, gens={GENS} (single run, so noisy; see saved summary below)")
    print(f"{'method':<22}{'eps_spent':>10}{'2-way TV':>10}{'LR F1':>8}{'sexDP gap':>11}{'MIA AUC':>9}")
    for _, r in df.iterrows():
        print(f"{r['method']:<22}{r.eps_spent:>10.3f}{r.tv_2way:>10.4f}{r.LR_f1:>8.3f}"
              f"{r.sex_dp_gap:>11.3f}{r.mia_auc:>9.3f}")
    print("Note: 150 gens is a short GA budget, so the live LR F1 is far below the saved multi-seed "
          "summary (the GA is optimizer-limited, see RESULTS_PHASE2.md). Read the 2-way TV and MIA columns live.")
    summ = HERE / "results" / "results_summary.csv"
    if summ.exists():
        S = pd.read_csv(summ)
        S = S[S.eps == EPS]
        print("\nSaved headline (mean over seeds, eps=2, from results_summary.csv):")
        for _, r in S.iterrows():
            print(f"  {r['method']}: 2-way TV {r.tv_2way_mean:.4f}, LR F1 {r.LR_f1_mean:.3f}, "
                  f"sex DP gap {r.LR_sex_dp_mean:.3f}, MIA AUC {r.mia_auc_mean:.3f} (n_seeds={int(r.n_seeds)})")
    print(f"\ntotal demo time: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
