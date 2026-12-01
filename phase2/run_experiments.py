"""Stage 6: experiment runner. Usage (from project root):
  python phase2\\run_experiments.py --fast | --full [--resume] [--baselines]
Every finished run is appended to results\\runs.csv immediately, so a crash loses nothing."""
import argparse
import csv
import json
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

RES = HERE / "results"
RUNS = RES / "runs.csv"
HIST = RES / "histories.json"
BASE = RES / "real_baseline.csv"
FAST = dict(eps=[0.5, 2.0, 8.0], seeds=3, gens=200)
FULL = dict(eps=[0.1, 0.5, 1.0, 2.0, 5.0, 10.0], seeds=5, gens=400)
ABL_EPS, ABL_SEEDS = 2.0, 3
ABL = {"k": [13, 26, 39], "pop": [10, 20, 40], "m": [1000, 2000, 5000], "delta": [0.0, 0.5, 1.0, 2.0]}


def load_data():
    R = pd.read_csv(HERE / "data" / "adult_wide_train.csv").to_numpy()
    T = pd.read_csv(HERE / "data" / "adult_wide_test.csv").to_numpy()
    return R, T


def run_one(mkey, R, T, eps, seed, gens, **kw):
    t0 = time.time()
    S, acc, info, sel = METHODS[mkey](R, DOMAIN_WIDE, eps, seed, gens, **kw)
    acc.check(eps)
    row = {"eps": eps, "seed": seed, "method": mkey, "eps_spent": acc.total, "gens": gens,
           "n_selected": len(sel), "selected": ";".join(f"{a}-{b}" for a, b in sel)}
    row.update(ev.evaluate_all(S, R, T, sel, seed, tag=f"{mkey} eps={eps} seed={seed}"))
    row["seconds"] = time.time() - t0
    return row, info


def append_row(row):
    RES.mkdir(exist_ok=True)
    new = not RUNS.exists()
    if not new:
        cols = list(pd.read_csv(RUNS, nrows=0).columns)
        assert set(cols) == set(row), "runs.csv schema mismatch; delete runs.csv or use --resume with same code"
    else:
        cols = list(row)
    with open(RUNS, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        if new:
            w.writeheader()
        w.writerow(row)


def done_keys():
    if not RUNS.exists():
        return set()
    d = pd.read_csv(RUNS, keep_default_na=False, dtype={"param": str})  # "" must stay "", not NaN
    d["eps"], d["seed"], d["gens"] = d["eps"].astype(float), d["seed"].astype(int), d["gens"].astype(int)
    return set(zip(d["exp"], d["param"].astype(str), d["eps"], d["seed"], d["method"], d["gens"]))


def real_baseline(R, T):
    if BASE.exists():
        return
    row = {"method": "real"}
    row.update(ev.utility_fairness(R, T, DOMAIN_WIDE, "real_train"))
    row.update(ev.test_base_rate_gaps(T))
    pd.DataFrame([row]).to_csv(BASE, index=False, encoding="utf-8")


def project(R, T, cfg):
    """Time ONE fast configuration (eps=2, seed 0, all 4 methods) and project the total."""
    t0 = time.time()
    t_ga = 0.0
    for mk in METHODS:
        r, _ = run_one(mk, R, T, 2.0, 0, FAST["gens"])
        t_ga += r["seconds"]
    one = time.time() - t0  # seconds for one (eps, seed) with all 4 methods at 200 gens
    scale = cfg["gens"] / FAST["gens"]
    main = len(cfg["eps"]) * cfg["seeds"] * one * (1 + 0.8 * (scale - 1))  # GA part scales, eval does not
    return one, main


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--baselines", action="store_true")
    a = ap.parse_args()
    if not (a.fast or a.full):
        ap.error("choose --fast or --full")
    cfg = dict(FULL if a.full else FAST)
    RES.mkdir(exist_ok=True)
    R, T = load_data()
    T0 = time.time()
    if not a.resume and RUNS.exists():
        # Without --resume we start clean, but keep the old file instead of overwriting it silently.
        RUNS.rename(RES / f"runs_old_{int(time.time())}.csv")
    real_baseline(R, T)

    one, main_est = project(R, T, cfg)
    abl_est = 0.0
    if a.full:
        abl_est = sum(len(v) for v in ABL.values()) * ABL_SEEDS * one / 4 * 2.0  # M3 only, ~2x heavier
    total = main_est + abl_est
    print(f"one (eps,seed) with 4 methods at {FAST['gens']} gens: {one:.1f}s")
    print(f"projected total for this run: {total / 60:.1f} min")
    if a.full and total > 45 * 60:
        cfg["seeds"] = 3
        print("projected > 45 min: using 3 seeds instead of 5")

    done = done_keys()
    hists = json.load(open(HIST, encoding="utf-8")) if HIST.exists() else {}
    jobs = [("main", "", e, s, mk, cfg["gens"], {}) for s in range(cfg["seeds"])
            for e in cfg["eps"] for mk in METHODS]
    if a.full:
        g = cfg["gens"]
        for s in range(ABL_SEEDS):
            for k in ABL["k"]:
                jobs.append(("abl_k", str(k), ABL_EPS, s, "M3", g, {"rounds": k}))
            for p in ABL["pop"]:
                jobs.append(("abl_pop", str(p), ABL_EPS, s, "M3", g, {"pop": p}))
            for m in ABL["m"]:
                jobs.append(("abl_m", str(m), ABL_EPS, s, "M3", g, {"m": m}))
            for dl in ABL["delta"]:
                jobs.append(("abl_delta", str(dl), ABL_EPS, s, "M3", g, {"delta": dl}))
    for i, (exp, param, e, s, mk, g, kw) in enumerate(jobs):
        if (exp, param, e, s, mk, g) in done:
            continue
        row, info = run_one(mk, R, T, e, s, g, **kw)
        row = {"exp": exp, "param": param, **row}
        append_row(row)
        if exp == "main" and e == 2.0 and s == 0:
            hists[mk] = info["history"]
            json.dump(hists, open(HIST, "w", encoding="utf-8"))
        print(f"[{i + 1}/{len(jobs)}] {exp} {param} eps={e} seed={s} {mk} "
              f"({row['seconds']:.1f}s, elapsed {(time.time() - T0) / 60:.1f} min)", flush=True)
    if ev.LOG:
        (RES / "eval_log.txt").write_text("\n".join(sorted(set(ev.LOG))), encoding="utf-8")
    if a.baselines:
        import baselines
        baselines.run_baselines(R, T)
    import make_report
    make_report.main(total_minutes=(time.time() - T0) / 60, mode="full" if a.full else "fast")
    print(f"done in {(time.time() - T0) / 60:.1f} min")


if __name__ == "__main__":
    main()
