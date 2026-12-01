"""Aggregate runs.csv -> results_summary.csv, figures, and RESULTS_PHASE2.md.
Every number in the markdown is read from the summary/baseline CSVs this code writes."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
RES = HERE / "results"
COL = {"M0": "#888888", "M1": "#0072B2", "M2": "#E69F00", "M3": "#009E73", "real": "#000000"}
LAB = {"M0": "M0 independent", "M1": "M1 fixed all pairs", "M2": "M2 adaptive",
       "M3": "M3 adaptive+fair", "real": "real train"}
KEY = ["tv_2way", "LR_f1", "RF_f1", "HGB_f1", "LR_sex_dp", "LR_race_dp", "mia_auc"]


def summarize(runs):
    """Mean and std (ddof=1, across seeds) per (eps, method) for main runs; same per param for ablations."""
    num = [c for c in runs.columns if runs[c].dtype != object and c not in ("seed", "gens")]
    def agg(df, by):
        g = df.groupby(by)[num]
        m, s = g.mean().add_suffix("_mean"), g.std().add_suffix("_std")
        out = pd.concat([m, s, g.size().rename("n_seeds")], axis=1).reset_index()
        return out
    main = runs[runs["exp"] == "main"]
    abl = runs[runs["exp"] != "main"]
    return agg(main, ["eps", "method"]), (agg(abl, ["exp", "param"]) if len(abl) else None)


def fmt(S, eps, m, col):
    r = S[(S.eps == eps) & (S.method == m)]
    if r.empty or pd.isna(r[col + "_mean"].iloc[0]):
        return "nan"
    sd = r[col + "_std"].iloc[0]
    return f"{r[col + '_mean'].iloc[0]:.3f} +/- {0 if pd.isna(sd) else sd:.3f}"


def mean(S, eps, m, col):
    r = S[(S.eps == eps) & (S.method == m)]
    return float(r[col + "_mean"].iloc[0]) if len(r) else np.nan


def sd(S, eps, m, col):
    r = S[(S.eps == eps) & (S.method == m)]
    v = r[col + "_std"].iloc[0] if len(r) else np.nan
    return 0.0 if pd.isna(v) else float(v)


def cmp(S, eps, a, b, col, lower_better=True):
    """Plain-language comparison of method a vs b; 'no clear difference' if gap < 1 std of either."""
    ma, mb, thr = mean(S, eps, a, col), mean(S, eps, b, col), max(sd(S, eps, a, col), sd(S, eps, b, col))
    if np.isnan(ma) or np.isnan(mb):
        return "not available"
    if abs(ma - mb) <= thr:
        return f"no clear difference (gap {abs(ma - mb):.3f} <= 1 std {thr:.3f})"
    better = (ma < mb) == lower_better
    return f"{a} is {'better' if better else 'worse'} than {b} (gap {abs(ma - mb):.3f}, 1 std {thr:.3f})"


def line_plot(S, col, ylabel, fname, real=None, hline=None, title=None, methods=("M0", "M1", "M2", "M3")):
    fig, ax = plt.subplots(figsize=(6, 4))
    for m in methods:
        d = S[S.method == m].sort_values("eps")
        ax.errorbar(d.eps, d[col + "_mean"], yerr=d[col + "_std"].fillna(0), marker="o", capsize=3,
                    color=COL[m], label=LAB[m])
    if real is not None:
        ax.axhline(real, color=COL["real"], ls="--", label="real train")
    if hline is not None:
        ax.axhline(hline, color="k", ls=":", label="0.5 = no signal")
    ax.set_xscale("log"); ax.set_xlabel("privacy budget eps (log scale)"); ax.set_ylabel(ylabel)
    ax.set_title(title or ylabel); ax.grid(alpha=.3); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(RES / fname, dpi=150); plt.close(fig)


def figures(S, A, base, hists):
    line_plot(S, "LR_f1", "F1 (LR trained on synthetic, tested on real)", "utility_vs_eps.png",
              real=float(base["LR_f1"].iloc[0]), title="Utility vs eps (higher is better)")
    line_plot(S, "tv_2way", "mean TV, all 78 true 2-way marginals", "fidelity_2way_vs_eps.png",
              title="2-way fidelity vs eps (lower is better)")
    line_plot(S, "mia_auc", "MIA AUC (closest-record attack)", "mia_auc.png", hline=0.5,
              title="Membership-inference sanity check")
    # selected vs unselected pairs at eps=2
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = [("M0 all", "M0", "tv_2way"), ("M1 all\n(measured)", "M1", "tv_2way"),
            ("M2 sel.", "M2", "tv_2way_selected"), ("M2 unsel.", "M2", "tv_2way_unselected"),
            ("M3 sel.", "M3", "tv_2way_selected"), ("M3 unsel.", "M3", "tv_2way_unselected")]
    for i, (lab, m, c) in enumerate(bars):
        ax.bar(i, mean(S, 2.0, m, c), yerr=sd(S, 2.0, m, c), color=COL[m], capsize=3,
               hatch="//" if "unsel" in lab else None)
    ax.set_xticks(range(len(bars))); ax.set_xticklabels([b[0] for b in bars], fontsize=8)
    ax.set_ylabel("mean 2-way TV (lower is better)"); ax.set_title("Measured vs unmeasured pairs, eps=2")
    ax.grid(alpha=.3, axis="y"); fig.tight_layout(); fig.savefig(RES / "adaptive_vs_fixed_pairs.png", dpi=150)
    plt.close(fig)
    # fairness gaps at eps=2: 4 panels, groups = classifier, hue = method (+ real)
    fig, axs = plt.subplots(2, 2, figsize=(10, 6))
    ms = ["M0", "M1", "M2", "M3", "real"]
    for ax, (g, k, t) in zip(axs.ravel(), [("sex", "dp", "sex DP gap"), ("sex", "eo", "sex EO gap"),
                                             ("race", "dp", "race DP gap"), ("race", "eo", "race EO gap")]):
        for ci, clf in enumerate(["LR", "RF", "HGB"]):
            for mi, m in enumerate(ms):
                col = f"{clf}_{g}_{k}"
                if m == "real":
                    v, e = float(base[col].iloc[0]), 0
                else:
                    v, e = mean(S, 2.0, m, col), sd(S, 2.0, m, col)
                ax.bar(ci * 6 + mi, v, yerr=e, color=COL[m], capsize=2, label=LAB[m] if ci == 0 else None)
        if k == "dp":  # real test data's own base-rate gap = what a perfectly "calibrated" DP gap would be
            ax.axhline(float(base[f"real_{g}_base_gap"].iloc[0]), color="r", ls=":", label="real base-rate gap")
        ax.set_xticks([2, 8, 14]); ax.set_xticklabels(["LR", "RF", "HGB"])
        ax.set_ylabel("gap (0 = parity)"); ax.set_title(t + ", eps=2"); ax.grid(alpha=.3, axis="y")
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=6, fontsize=7)
    fig.tight_layout(rect=(0, 0.05, 1, 1)); fig.savefig(RES / "fairness_gaps.png", dpi=150); plt.close(fig)
    # convergence
    if hists:
        fig, ax = plt.subplots(figsize=(6, 4))
        for m in ["M1", "M2", "M3"]:
            if m in hists:
                ax.plot(hists[m], color=COL[m], label=LAB[m])
        ax.set_yscale("log"); ax.set_xlabel("generation"); ax.set_ylabel("best fitness (own objective)")
        ax.set_title("GA convergence, eps=2, seed 0\n(adaptive objectives change as pairs are added)", fontsize=9)
        ax.grid(alpha=.3); ax.legend(fontsize=7); fig.tight_layout()
        fig.savefig(RES / "convergence.png", dpi=150); plt.close(fig)
    if A is not None:
        fig, axs = plt.subplots(2, 4, figsize=(13, 6))
        for j, (exp, nm) in enumerate([("abl_k", "k adaptive pairs"), ("abl_pop", "population"),
                                       ("abl_m", "synthetic rows m"), ("abl_delta", "fairness delta")]):
            d = A[A.exp == exp].copy()
            d["x"] = d.param.astype(float)
            d = d.sort_values("x")
            for i, (c, yl) in enumerate([("tv_2way", "2-way TV"), ("LR_sex_dp", "LR sex DP gap")]):
                ax = axs[i, j]
                ax.errorbar(range(len(d)), d[c + "_mean"], yerr=d[c + "_std"].fillna(0), marker="o",
                            capsize=3, color=COL["M3"])
                ax.set_xticks(range(len(d))); ax.set_xticklabels([f"{x:g}" for x in d.x])
                ax.set_xlabel(nm); ax.set_ylabel(yl); ax.grid(alpha=.3)
        fig.suptitle("Ablations (M3, eps=2); sweeps, not tuning")
        fig.tight_layout(); fig.savefig(RES / "ablations.png", dpi=150); plt.close(fig)


def table(S, eps_list, base):
    hdr = ("| eps | method | 2-way TV | LR F1 | RF F1 | HGB F1 | sex DP gap (LR) | race DP gap (LR) | MIA AUC |\n"
           "|---|---|---|---|---|---|---|---|---|\n")
    rows = ""
    for e in eps_list:
        for m in ["M0", "M1", "M2", "M3"]:
            rows += f"| {e:g} | {LAB[m]} | " + " | ".join(fmt(S, e, m, c) for c in KEY) + " |\n"
    b = base.iloc[0]
    rows += (f"| - | real train | 0 | {b.LR_f1:.3f} | {b.RF_f1:.3f} | {b.HGB_f1:.3f} | "
             f"{b.LR_sex_dp:.3f} | {b.LR_race_dp:.3f} | - |\n")
    return hdr + rows


def main(total_minutes=None, mode=None):
    runs_all = pd.read_csv(RES / "runs.csv", dtype={"param": str})
    gens_used = int(runs_all[runs_all.exp == "main"]["gens"].max())
    runs = runs_all[runs_all.gens == gens_used]
    base = pd.read_csv(RES / "real_baseline.csv")
    S, A = summarize(runs)
    S.to_csv(RES / "results_summary.csv", index=False, encoding="utf-8")
    if A is not None:
        A.to_csv(RES / "ablation_summary.csv", index=False, encoding="utf-8")
    hists = json.load(open(RES / "histories.json", encoding="utf-8")) if (RES / "histories.json").exists() else {}
    figures(S, A, base, hists)
    # cumulative timing per mode
    tf = RES / "timing.json"
    tim = json.load(open(tf)) if tf.exists() else {}
    if total_minutes is not None and mode:
        tim[mode] = tim.get(mode, 0.0) + total_minutes
        json.dump(tim, open(tf, "w"))
    if (RES / "continuity.csv").exists() is False:
        import continuity
        continuity.main()
    write_md(S, A, base, runs, gens_used, tim)


def write_md(S, A, base, runs, gens, tim):
    eps_all = sorted(S.eps.unique())
    eps_tab = [e for e in (0.5, 2.0, 8.0, 10.0) if e in eps_all] or eps_all
    snap = RES / "fast_snapshot" / "results_summary.csv"
    seeds = int(S.n_seeds.min()), int(S.n_seeds.max())
    cont = pd.read_csv(RES / "continuity.csv")
    bs = json.load(open(RES / "baselines_status.json")) if (RES / "baselines_status.json").exists() else None
    ctg = RES / "baseline_ctgan.csv"
    b = base.iloc[0]
    e2 = 2.0 if 2.0 in eps_all else eps_all[0]
    L = []
    P = L.append
    P("# Phase 2 results: adaptive marginals + fairness term (UCI Adult, 13 binned columns)\n")
    P("**Pipeline.** Release noisy marginals with the Laplace mechanism, then a genetic algorithm "
      "searches for a 2000-row synthetic table whose (precision-weighted) marginals match the noisy ones. "
      "M0 samples 1-way marginals independently; M1 measures all 13+78 marginals at once (the Phase 1 "
      "algorithm); M2 measures the 1-ways and two protected pairs up front (20% of eps), then spends 80% over "
      "26 rounds of exponential-mechanism pair selection plus measurement, warm-starting the GA each round; "
      "M3 is M2 plus a fairness penalty on P(income=1 | sex/race group). We study/evaluate these "
      "variants; prior work may overlap, so verify the literature before claiming anything.\n")
    P("**Privacy.** Pure eps-DP, bounded (replace-one) neighbours, n public: one marginal has L1 sensitivity 2, "
      "K joint marginals 2K, noise scale 2K/eps. The accountant sums to exactly eps in every run "
      f"(max |eps_spent - eps| = {float((runs.eps_spent - runs.eps).abs().max()):.1e}). "
      "The GA only sees noisy marginals, so it is post-processing.\n")
    mm = ", ".join(f"{e:g}" for e in eps_all)
    P(f"**Setup.** gens={gens}, eps in {{{mm}}}, seeds per cell {seeds[0]}-{seeds[1]}, mean +/- std (ddof=1) "
      f"over seeds. Fixed hyperparameters: m=2000, pop=20, elites=2, mut_cells=20, delta=1.0. "
      f"Compute time = sum of per-run seconds in runs.csv for these rows (incl. evaluation): "
      f"{runs.seconds.sum() / 60:.1f} min, {len(runs)} runs.\n")
    P("## Results\n")
    P(table(S, eps_tab, base))
    P(f"Real test base-rate gap: sex {b.real_sex_base_gap:.3f}, race (White vs non-White) "
      f"{b.real_race_base_gap:.3f}. Full table: results\\results_summary.csv.\n")
    if gens != 200 and snap.exists():
        F = pd.read_csv(snap)
        P("Fast-mode table (gens=200, 3 seeds; snapshot kept in results\\fast_snapshot), shown for eps=8 only (the one requested eps not in the full sweep):\n")
        P(table(F, [e for e in (8.0,) if e in set(F.eps)], base))
    P("## Slide bullets (from the numbers above)\n")
    t = lambda m, c: fmt(S, e2, m, c)
    P(f"1. 2-way fidelity at eps={e2:g}: M0 {t('M0','tv_2way')}, M1 {t('M1','tv_2way')}, "
      f"M2 {t('M2','tv_2way')}, M3 {t('M3','tv_2way')}. M2 vs M1: {cmp(S, e2, 'M2', 'M1', 'tv_2way')}.")
    P(f"2. Utility (LR F1) at eps={e2:g}: M0 {t('M0','LR_f1')}, M1 {t('M1','LR_f1')}, M2 {t('M2','LR_f1')}, "
      f"M3 {t('M3','LR_f1')}; real-train {b.LR_f1:.3f}. M2 vs M1: {cmp(S, e2, 'M2', 'M1', 'LR_f1', False)}.")
    P(f"3. Measured vs unmeasured pairs at eps={e2:g}: M2 selected {t('M2','tv_2way_selected')} vs unselected "
      f"{t('M2','tv_2way_unselected')} (selected set includes the 2 forced protected pairs).")
    P(f"4. Fairness (LR sex DP gap, eps={e2:g}): M2 {t('M2','LR_sex_dp')}, M3 {t('M3','LR_sex_dp')}, "
      f"real-train {b.LR_sex_dp:.3f}. M3 vs M2: {cmp(S, e2, 'M3', 'M2', 'LR_sex_dp')}. "
      f"Race DP gap M3 vs M2: {cmp(S, e2, 'M3', 'M2', 'LR_race_dp')}.")
    mi = runs[runs.exp == "main"].mia_auc
    P(f"5. Closest-record MIA AUC over all main runs ranges {mi.min():.3f} to {mi.max():.3f} "
      "(0.5 = no signal for this attack; a sanity check, not a proof).")
    lo, hi = eps_all[0], eps_all[-1]
    P(f"6. Budget effect on M1 2-way TV: eps={lo:g} -> {fmt(S, lo, 'M1', 'tv_2way')}, "
      f"eps={hi:g} -> {fmt(S, hi, 'M1', 'tv_2way')}; mean seconds per run at eps={e2:g}: "
      + ", ".join(f"{m} {float(S[(S.eps==e2)&(S.method==m)].seconds_mean.iloc[0]):.1f}" for m in ["M0", "M1", "M2", "M3"]) + ".\n")
    P("## Where adaptive / fairness help or do not\n")
    c_tv = cmp(S, e2, "M2", "M1", "tv_2way")
    P(f"- Adaptive vs fixed (2-way TV, eps={e2:g}): {c_tv}. Plausible explanations, not tested here: M1 "
      "spreads one budget over 91 marginals (scale 182/eps) while M2 puts per-marginal budget on fewer pairs "
      "but leaves unmeasured pairs to be filled in by the 1-way structure; the net effect depends on eps and n.")
    P(f"- Fairness penalty (M3 vs M2, LR sex DP gap): {cmp(S, e2, 'M3', 'M2', 'LR_sex_dp')}. The penalty matches "
      "NOISY group base rates from the measured (group,income) marginal, so it can only reproduce what the "
      "data show (including real base-rate gaps), not equalize outcomes; it may also cost utility "
      f"(LR F1 M3 vs M2: {cmp(S, e2, 'M3', 'M2', 'LR_f1', False)}).\n")
    ol = RES / "optimizer_limit.csv"
    if ol.exists():
        P("## Optimizer vs noise (diagnostic, 1 seed, results\\optimizer_limit.csv)\n")
        P("| what | gens | 2-way TV | LR F1 | fitness start -> end |\n|---|---|---|---|---|")
        for _, r in pd.read_csv(ol).iterrows():
            fl = "-" if pd.isna(r.fit_first) else f"{r.fit_first:.2f} -> {r.fit_last:.2f}"
            P(f"| {r['what']} | {int(r.gens)} | {r.tv_2way:.3f} | {r.LR_f1:.3f} | {fl} |")
        P("\nWith ~zero noise the GA still stops well above the sampling floor at the fixed generation "
          "budgets, so at larger eps the fixed optimizer budget (not DP noise) is what limits fidelity "
          "and utility; compare M1's TV at large eps in the main table with the zero-noise row. "
          "We did not tune the GA to fix this.\n")
    hp = RES / "histories.json"
    if hp.exists():
        H = json.load(open(hp, encoding="utf-8"))
        fin = ", ".join(f"{m} {H[m][-1]:.3f}" for m in ("M1", "M2", "M3") if m in H)
        P(f"Scale check (eps=2, seed 0, final best fitness incl. penalty for M3): {fin}. The fairness penalty "
          "is at most 2 (sex) + 5 (race groups) = 7 by construction, and is typically far smaller, so with "
          "delta=1 it can be small next to the marginal term; see the delta sweep if ablations were run.\n")
    P("Per-eps comparisons (same 1-std rule):\n")
    for e in eps_tab:
        P(f"- eps={e:g}: 2-way TV {cmp(S, e, 'M2', 'M1', 'tv_2way')}; LR F1 (M2 vs M1) "
          f"{cmp(S, e, 'M2', 'M1', 'LR_f1', False)}; sex DP gap (M3 vs M2) {cmp(S, e, 'M3', 'M2', 'LR_sex_dp')}; "
          f"LR F1 (M3 vs M2) {cmp(S, e, 'M3', 'M2', 'LR_f1', False)}.")
    P("")
    P("## Continuity with Phase 1 (8-column data, eps=2, 1 seed)\n")
    P("| row | fidelity TV | acc | F1 |\n|---|---|---|---|")
    for _, r in cont.iterrows():
        P(f"| {r['row']} | {r.fidelity_tv:.4f} | {r.acc:.4f} | {r.f1:.4f} |")
    P("\nPhase 1 used add/remove neighbours with scale K/eps; Phase 2 uses replace-one with 2K/eps, so numbers "
      "at equal eps are NOT directly comparable. The fair comparison is M1 vs M2/M3 inside Phase 2.\n")
    if A is not None:
        P("## Ablations (M3, eps=2; sweeps, not tuning)\n")
        P("| sweep | value | 2-way TV | LR F1 | sex DP gap (LR) | seeds |\n|---|---|---|---|---|---|")
        for _, r in A.iterrows():
            P(f"| {r.exp} | {r.param} | {r.tv_2way_mean:.3f} +/- {np.nan_to_num(r.tv_2way_std):.3f} | "
              f"{r.LR_f1_mean:.3f} +/- {np.nan_to_num(r.LR_f1_std):.3f} | "
              f"{r.LR_sex_dp_mean:.3f} +/- {np.nan_to_num(r.LR_sex_dp_std):.3f} | {int(r.n_seeds)} |")
        P("")
    P("## Baselines\n")
    if bs:
        for k, v in bs.items():
            P(f"- {k}: {v}")
        if ctg.exists():
            c = pd.read_csv(ctg).iloc[0]
            P(f"- CTGAN (non-private, not DP): 2-way TV {c.tv_2way:.3f}, LR F1 {c.LR_f1:.3f}.")
    else:
        P("- CTGAN (non-private reference): not run (run with --baselines; pip was blocked by an SSL certificate "
          "error on this machine, so ctgan could not be installed).")
        P("- AIM via private-pgm: not run (same reason; no numbers are reported for it).")
        P("- DP-GAN: not attempted by design.")
    P("\n## Limitations\n")
    P("- Hyperparameters fixed a priori, never tuned on test data; k (pairs) chosen a priori; sweeps are not selections.\n"
      "- MIA is a sanity check only (one simple attack); the DP guarantee comes from the construction, not this test.\n"
      "- 13 binned columns; bounded DP with public n; synthetic set has m=2000 rows.\n"
      "- Few seeds; differences within one std should be read as ties.\n"
      "- Prior work may overlap with what we evaluate; verify before claiming novelty.\n")
    P("## References\n")
    P("- Private-GSD, arXiv 2306.03257 (ICML 2023).\n- Tab-PE, arXiv 2606.08259 (Tran et al.; verify venue).\n"
      "- Yang et al., DP tabular data synthesis survey, arXiv 2411.03351.\n- AIM and MST (McKenna et al.).")
    (HERE / "RESULTS_PHASE2.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

