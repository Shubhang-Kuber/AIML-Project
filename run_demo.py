"""One-command demo: run the pipeline, then build results/demo.html and open it.

Usage:
  python run_demo.py            # reuse existing GA results if present (fast)
  python run_demo.py --full     # re-run the full GA (~5 min)
"""
import argparse, base64, html, os, subprocess, sys, time, webbrowser
import pandas as pd

from prepare_adult import KEEP

LABELS = {
    "age": ["<=24", "25-34", "35-44", "45-59", "60+"],
    "education": ["School", "HS-grad", "Some-college/Assoc", "Bachelors+"],
    "marital": ["Married", "Never-married", "Other"],
    "sex": ["Female", "Male"],
    "hours": ["<=34", "35-45", "46+"],
    "income": ["<=50K", ">50K"],
}


def run(args):
    print(">", " ".join(args))
    subprocess.run([sys.executable] + args, check=True)


def img(path):
    with open(path, "rb") as f:
        return "data:image/png;base64," + base64.b64encode(f.read()).decode()


def decode(df):
    df = df.copy()
    for c, labs in LABELS.items():
        df[c] = df[c].map(lambda v: labs[v])
    return df


def table(df):
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    body = "".join("<tr>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in r) + "</tr>"
                   for r in df.itertuples(index=False))
    return f"<div class='scroll'><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"


def build_page(runtime):
    res = pd.read_csv("results/results.csv")
    base = res.iloc[0]
    syn = res.iloc[1:]
    best = syn.loc[syn["acc"].idxmax()]
    real = decode(pd.read_csv("data/adult_train_enc.csv")[KEEP].sample(8, random_state=1))
    samples = "".join(
        f"<h3>ε = {e}</h3>" + table(decode(pd.read_csv(f"results/synthetic_adult_eps{e}.csv")[KEEP].head(8)))
        for e in [0.5, 2.0, 8.0])
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>DP Synthetic Adult</title>
<style>
:root{{--bg:#f7f7f5;--card:#fff;--fg:#1d1d1f;--muted:#666;--line:#e3e3e0;--accent:#2f6fde}}
@media (prefers-color-scheme:dark){{:root{{--bg:#151517;--card:#1f1f22;--fg:#ececec;--muted:#a0a0a5;--line:#333338;--accent:#6d9cf0}}}}
*{{box-sizing:border-box}}
body{{margin:0;background:var(--bg);color:var(--fg);font:15px/1.55 system-ui,Segoe UI,sans-serif}}
main{{max-width:1000px;margin:0 auto;padding:32px 16px 64px}}
h1{{font-size:28px;margin:0 0 4px}} h2{{margin:40px 0 12px;font-size:20px}} h3{{font-size:15px;margin:20px 0 8px;color:var(--muted)}}
.sub{{color:var(--muted);margin:0 0 24px}}
.kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px}}
.kpi{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px}}
.kpi b{{display:block;font-size:26px;color:var(--accent)}} .kpi span{{color:var(--muted);font-size:13px}}
.steps{{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px;counter-reset:s}}
.step{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px}}
.step::before{{counter-increment:s;content:counter(s);display:inline-block;width:22px;height:22px;border-radius:50%;background:var(--accent);color:#fff;text-align:center;font-size:13px;line-height:22px;margin-right:8px}}
.scroll{{overflow-x:auto;background:var(--card);border:1px solid var(--line);border-radius:10px}}
table{{border-collapse:collapse;width:100%;font-size:14px}}
th,td{{padding:8px 12px;text-align:left;border-bottom:1px solid var(--line);white-space:nowrap}}
th{{color:var(--muted);font-weight:600}} tr:last-child td{{border-bottom:0}}
.plots{{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:12px}}
.plots img{{width:100%;background:#fff;border-radius:10px;border:1px solid var(--line)}}
footer{{color:var(--muted);font-size:13px;margin-top:40px}}
</style></head><body><main>
<h1>Differentially Private Synthetic Data via Evolutionary Search</h1>
<p class="sub">Private-GSD-style reimplementation on UCI Adult · 28 pairwise marginals · genetic algorithm</p>

<div class="kpis">
<div class="kpi"><b>{base['acc']:.1%}</b><span>Accuracy, trained on real data</span></div>
<div class="kpi"><b>{best['acc']:.1%}</b><span>Best accuracy, trained on DP synthetic data (ε={best['eps']})</span></div>
<div class="kpi"><b>{syn['fidelity_tv'].min():.3f}</b><span>Best mean TV distance to real marginals (lower is better)</span></div>
<div class="kpi"><b>{runtime}</b><span>Pipeline runtime for this page</span></div>
</div>

<h2>How it works</h2>
<div class="steps">
<div class="step"><b>Encode</b><br>30,162 real records → 8 categorical columns.</div>
<div class="step"><b>Measure once</b><br>All 28 two-way marginals + Laplace noise (scale 28/ε).</div>
<div class="step"><b>Evolve</b><br>GA evolves 2,000 fake rows to match the noisy marginals. Real data never touched again.</div>
<div class="step"><b>Evaluate</b><br>Train a classifier on the fake data and test it on real Adult test data.</div>
</div>

<h2>Results</h2>
<p class="sub">ε is the privacy budget: smaller ε = more noise = stronger privacy.</p>
{table(res)}

<h2>Plots</h2>
<div class="plots">
<img src="{img('results/fitness_curve.png')}" alt="GA error vs generation">
<img src="{img('results/utility_vs_eps.png')}" alt="Accuracy vs epsilon">
<img src="{img('results/fidelity_vs_eps.png')}" alt="Fidelity vs epsilon">
</div>

<h2>Real vs synthetic rows</h2>
<h3>Real (random sample)</h3>
{table(real)}
{samples}
<footer>Occupation and race are shown as integer codes. Single seed (0). Generated by run_demo.py.</footer>
</main></body></html>"""
    with open("results/demo.html", "w", encoding="utf-8") as f:
        f.write(page)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="re-run the full 5000-generation GA")
    a = ap.parse_args()
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    t0 = time.time()
    if a.full or not all(os.path.exists(f"data/adult_{s}_enc.csv") for s in ["train", "test"]):
        run(["prepare_adult.py"])
    have = all(os.path.exists(f"results/synthetic_adult_eps{e}.csv") for e in [0.5, 2.0, 8.0])
    if a.full or not have:
        run(["dp_ga_synth.py", "--gens", "5000"])
    else:
        print("Using existing synthetic data (pass --full to regenerate). Quick live GA demo:")
        run(["dp_ga_synth.py", "--quick"])
    run(["evaluate.py"])
    build_page(f"{time.time() - t0:.0f}s")
    path = os.path.abspath("results/demo.html")
    print("Demo page:", path)
    webbrowser.open("file:///" + path.replace("\\", "/"))
