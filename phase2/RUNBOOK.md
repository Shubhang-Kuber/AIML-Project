# RUNBOOK - Phase 2 (DP synthetic tabular data, adaptive marginals + fairness term)

Python note: on this machine the project `.venv` has no packages and its pip fails with an SSL
certificate error, so all commands use Python 3.13 (which has every package). Define once per CMD window:

    set PY=C:\Users\Kuber\AppData\Local\Programs\Python\Python313\python.exe

## Commands (run from the project root; times MEASURED on this machine)

| # | Command | Time |
|---|---|---|
| 1 | `cd "C:\Shubhang Kuber\Engineering 2024-2028\3rd Year All Docs\5th Semester\AIML\AIML-Project"` | - |
| 2 | `%PY% -m pip install -r phase2\requirements_phase2.txt` (already satisfied here) | 3 s |
| 3 | `%PY% phase2\prepare_adult_wide.py` | 1 s |
| 4 | `%PY% -m pytest phase2\tests -q` (14 tests) | 3 s |
| 5 | `%PY% phase2\run_experiments.py --fast` (36 runs + timing probe + docs/figures) | 3.0 min |
| 6 | `%PY% phase2\run_experiments.py --full --resume` (159 runs incl. ablations) | ~20 min (19.6 min sum of per-run times; an earlier --full pass crashed on an ablation bug, was fixed and resumed) |
| 7 | `%PY% phase2\demo.py` | 15 s |

`--full` without `--resume` moves the old runs.csv aside (kept as runs_old_*.csv). Regenerate docs/figures
from existing runs any time: `%PY% phase2\make_report.py`.

## Night-before checklist
1. Run steps 3-7 fully once; confirm `phase2\RESULTS_PHASE2.md` and 7 PNGs in `phase2\results` exist.
2. Open all PNGs in an image viewer and keep it open (fallback if the live demo fails).
3. Run `demo.py` once from a fresh CMD window; check it prints the 4-row table and the saved headline.
4. Re-read the "Limitations" section of RESULTS_PHASE2.md and the 6 Q&As below; verify the references yourself.
5. Check the laptop is charged, no pip/network needed at the venue, and `%PY%` is defined.

## 60-90 s live demo script
Run: `%PY% phase2\demo.py` (about 15 s).
- While it runs: "Four methods at eps=2. M0 samples each column independently. M1 measures all 91 marginals at
  once. M2 spends 20% of the budget up front, then picks which pairs to measure with the exponential
  mechanism. M3 adds a fairness penalty. The accountant is checked: every row spends exactly eps=2."
- Point at: the `eps_spent` column (2.000 for all), the `2-way TV` column (M0 worst; lower is better), the
  `MIA AUC` column (all about 0.5 = no signal for this simple attack).
- Say about LR F1: "This is one short 150-generation run, so utility looks low live. The multi-seed saved
  numbers printed below are the ones to quote." Then read the saved headline lines.
- Close with: "M2/M3 are not clearly better than M1 in our numbers; the fairness penalty does not change
  results much at delta=1. That is what the data show."

## Figures -> 8-slide deck
1. Title: no figure.
2. Problem: no figure (sharing Adult data without leaking individuals).
3. DP in 3 lines: `mia_auc.png` as a small inset (sanity check only), or no figure.
4. Method: `convergence.png` (GA fitness; adaptive objectives change as pairs are added).
5. Adaptive + fairness extension: `adaptive_vs_fixed_pairs.png`.
6. Results: `utility_vs_eps.png`, `fidelity_2way_vs_eps.png`, plus the table from RESULTS_PHASE2.md.
7. Fairness + privacy check: `fairness_gaps.png`, `mia_auc.png`.
8. Limitations / next steps: `ablations.png` (sweeps), optimizer-limit table, baselines not run.

## Likely questions (honest answers)
1. **Why not gradients / DP-SGD?** Tabular data with small discrete domains: noisy marginals are a compact,
   well-studied summary, and the search is gradient-free. DP-SGD GANs were out of scope (not attempted),
   so we make no claim against them.
2. **Why is this actually DP?** Real data is touched only by Laplace marginal measurements (scale 2K/eps under
   replace-one) and exponential-mechanism selection (sensitivity 2); the accountant sums these to eps, and
   the GA only sees the noisy outputs, so it is post-processing. `test_privacy.py` checks sensitivities,
   accounting, and that the GA code never imports pandas or reads files.
3. **How does it relate to Private-GSD?** It re-implements that general idea (evolutionary search over noisy
   marginals) and we study two extensions (adaptive pair selection, a fairness term). We claim no novelty;
   prior work may overlap and we have not completed a literature check.
4. **Why does eps=0.5 look bad?** Laplace scale is 2K/eps, i.e. 182/eps per cell for M1; at eps=0.5 small cells
   are swamped. The tables show the lower-eps rows with larger std. At higher eps the limit shifts to
   the GA budget (see the optimizer table in RESULTS_PHASE2.md).
5. **What does "n is public" mean?** Bounded DP: neighbours differ by replacing one record, so the dataset size
   is not protected. We rescale noisy counts to the true n; under add/remove DP that would leak n.
6. **Is the membership-inference test a proof?** No. It is one closest-record attack; AUC near 0.5 only says
   this attack found no signal. The guarantee comes from the construction.
