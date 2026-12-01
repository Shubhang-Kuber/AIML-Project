"""Optional baselines (--baselines). Each is wrapped in try/except; a skip is logged, never fabricated.
Status goes to results\\baselines_status.json and is quoted verbatim in RESULTS_PHASE2.md."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evaluate_p2 as ev
from prepare_adult_wide import DOMAIN_WIDE, COLS13


def run_baselines(R, T):
    status = {}
    # (a) NON-private CTGAN reference (an upper bound for utility, not a DP method)
    try:
        from ctgan import CTGAN
        df = pd.DataFrame(R, columns=COLS13)
        g = CTGAN(epochs=30, verbose=False)
        g.fit(df, discrete_columns=COLS13)
        S = g.sample(2000)[COLS13].to_numpy().astype(int)
        row = {"eps": "inf(non-private)", "method": "CTGAN"}
        row.update(ev.evaluate_all(S, R, T, [], 0, tag="CTGAN"))
        pd.DataFrame([row]).to_csv(HERE / "results" / "baseline_ctgan.csv", index=False, encoding="utf-8")
        status["CTGAN"] = "run (non-private, 30 epochs, 1 seed; results\\baseline_ctgan.csv)"
    except Exception as e:  # ImportError, API errors, ... all non-fatal
        status["CTGAN"] = f"not run: {type(e).__name__}: {str(e)[:150]}"
    # (b) AIM via private-pgm
    try:
        import mbi  # noqa: F401
        status["AIM"] = "not run: private-pgm importable but no AIM wrapper was implemented"
    except Exception as e:
        status["AIM"] = f"not run: private-pgm unavailable ({type(e).__name__})"
    status["DP-GAN"] = "not run: out of scope by design"
    (HERE / "results" / "baselines_status.json").write_text(json.dumps(status, indent=1), encoding="utf-8")
    print(status)
