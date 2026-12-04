"""Round-8 analysis: pool repeat runs of the key BlockPush comparison (intent selection, gamma 0.4, N=8, against
plain partial diffusion at gamma 0.2 and 0.4) and report the run-to-run spread.

usage: python analyze_round8.py RESULTS_DIR OUT_DIR
RESULTS_DIR holds bp_out/, r5_out/, r6_out/ and r8_out/ (round 8 CSVs).
Run 0 is the original run (r5 selection, bp_out diffusion, seeds 200000-200049); the round-6 K-sweep cells at
10 mm (same seeds, other noise stream) are kept as an extra replicate of that cell. Runs 1-3 use new initial
states (seeds 210000/220000/230000) and new noise streams.
Paired differences are computed within a run on the same initial state (same intent) and bootstrapped by
resampling initial states within each run.
"""
import sys, glob, pathlib
import numpy as np, pandas as pd

res, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
TREM = [5.0, 10.0, 20.0]


def load(path, run):
    d = pd.read_csv(path); d["run"] = run
    return d


parts = [load(res / "r5_out/sweep_bp_sel_04.csv", "0"), load(res / "bp_out/sweep_bp_diff_mid.csv", "0"),
         load(res / "r6_out/sweep_bp_k8t.csv", "0b"), load(res / "r6_out/sweep_bp_k1t.csv", "0b")]
for f in sorted(glob.glob(str(res / "r8_out/sweep_bp_r8_*.csv"))):
    parts.append(load(f, f.split("_s")[-1][:-4]))
d = pd.concat(parts, ignore_index=True)
d = d[d.tremor_mm.isin(TREM)]
if "k_samples" in d:
    d = d[~((d["mode"] == "select") & d.k_samples.notna() & (d.k_samples != 8))]
d["method"] = np.where(d["mode"] == "select", "select_0.4", "diff_" + d.gamma.round(1).astype(str))
for c in ["success", "intent_success", "first_block_ok"]:
    d[c] = d[c].astype(float)

# pooled table and per-run spread
rows = []
for m, g in d.groupby("method"):
    per_run = g.groupby("run").intent_success.mean()
    per_run_succ = g.groupby("run").success.mean()
    rows.append({"method": m, "episodes": len(g), "runs": g.run.nunique(), "success": g.success.mean(),
                 "intent": g.intent_success.mean(), "first_block": g.first_block_ok.mean(), "dev_mm": g.dev_mm.mean(),
                 "intent_run_min": per_run.min(), "intent_run_max": per_run.max(), "intent_run_sd": per_run.std(ddof=1),
                 "success_run_min": per_run_succ.min(), "success_run_max": per_run_succ.max()})
tab = pd.DataFrame(rows)
tab.round(3).to_csv(out / "round8_pooled.csv", index=False)
print(tab.round(3).to_string(index=False))

cells = d.groupby(["method", "run", "tremor_mm"]).agg(n=("success", "size"), success=("success", "mean"),
                                                         intent=("intent_success", "mean"),
                                                         first_block=("first_block_ok", "mean")).reset_index()
cells.round(3).to_csv(out / "round8_cells.csv", index=False)
print(cells.pivot_table(index=["run", "tremor_mm"], columns="method", values="intent").round(2).to_string())

# paired differences, bootstrapped over initial states within run
rng = np.random.default_rng(0)
key = ["run", "tremor_mm", "seed"]
sel = d[d.method == "select_0.4"].set_index(key)
diffs = []
for base in ["diff_0.4", "diff_0.2"]:
    b = d[d.method == base].set_index(key)
    j = sel[["success", "intent_success"]].join(b[["success", "intent_success"]], how="inner", rsuffix="_b").reset_index()
    for metric in ["success", "intent_success"]:
        j["x"] = j[metric] - j[metric + "_b"]
        groups = [g.groupby("seed").x.sum().to_numpy()
                  for _, g in j.groupby("run")]
        n_tot = len(j)
        boots = []
        for _ in range(4000):
            s = 0.0
            for arr in groups:
                s += arr[rng.integers(0, len(arr), len(arr))].sum()
            boots.append(s / n_tot)
        diffs.append({"vs": base, "metric": metric, "pairs": n_tot, "diff": j.x.mean(),
                      "ci_lo": np.percentile(boots, 2.5), "ci_hi": np.percentile(boots, 97.5)})
diffs = pd.DataFrame(diffs)
diffs.round(3).to_csv(out / "round8_paired.csv", index=False)
print(diffs.round(3).to_string(index=False))
