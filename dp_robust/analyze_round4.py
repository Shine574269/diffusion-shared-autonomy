"""Round-4 analysis: ablations of the adaptive copilot, the latency-aware variant, and the comparison with a
per-setting oracle choice of fixed gamma (from round 3).

usage: python analyze_round4.py ROUND3_TABLE.csv ROUND4_DIR OUT_DIR
Writes OUT_DIR/ablation_table.csv (variant x setting), ablation_overall.csv, oracle_table.csv.
All round-4 variants share seeds and error realisations (same condition ids), so differences between
variants are paired; a paired bootstrap over episodes gives the 95% interval of each variant minus 'full'.
"""
import sys, glob, pathlib
import numpy as np, pandas as pd

r3_table, r4, out = map(pathlib.Path, sys.argv[1:4])
out.mkdir(parents=True, exist_ok=True)


def setting(r):
    if r.tremor > 0: return f"Tremor {r.tremor:g} px"
    if r.bias > 0: return f"Bias {r.bias:g} px"
    if r.latency > 0: return f"Latency {r.latency:g} steps"
    return "No error"


d = pd.concat([pd.read_csv(f) for f in glob.glob(str(r4 / "sweep_r4_*.csv"))], ignore_index=True)
d["setting"] = d.apply(setting, axis=1)
d["label"] = d.apply(lambda r: r.variant if abs(r.lam - 0.8) < 1e-9 else f"{r.variant} (lam {r.lam:g})", axis=1)
t = (d.groupby(["label", "setting"]).agg(n=("success", "size"), success=("success", "mean"),
                                         dev=("fidelity_intent", "mean"), gamma_eff=("gamma_eff", "mean"),
                                         lag_est=("lag_est", "mean")).reset_index())
t.round(3).to_csv(out / "ablation_table.csv", index=False)

# paired bootstrap of (variant - full) in mean success over settings
rng = np.random.default_rng(0)
full = d[d.label == "full"].set_index(["setting", "seed"])
rows = []
for lab, g in d.groupby("label"):
    g = g.set_index(["setting", "seed"])
    j = g.join(full[["success", "fidelity_intent"]], rsuffix="_full", how="inner")
    diff = (j.success.astype(float) - j.success_full.astype(float)).to_numpy()
    boots = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(2000)]
    lat = g.reset_index(); lat = lat[lat.setting.str.startswith("Latency")]
    s = t[t.label == lab]
    rows.append({"variant": lab, "success_mean": s.success.mean(), "success_worst": s.success.min(),
                 "dev_mean": s.dev.mean(), "latency_success": lat.success.mean(),
                 "d_success_vs_full": diff.mean(), "ci_lo": np.percentile(boots, 2.5),
                 "ci_hi": np.percentile(boots, 97.5)})
ov = pd.DataFrame(rows).sort_values("success_mean", ascending=False)
ov.round(3).to_csv(out / "ablation_overall.csv", index=False)
print(ov.round(3).to_string(index=False))
print(t.pivot(index="setting", columns="label", values="success").round(2).to_string())

# oracle: per setting, the best fixed gamma by success (round 3, incl. gamma 0 and 1)
g = pd.read_csv(r3_table)
fx = g[g["mode"].isin(["operator", "copilot", "diffusion"])]
orc = []
for st, s in fx.groupby("setting"):
    best = s.loc[s.success.idxmax()]
    near = s[s.success >= best.success - 0.05]; fid = near.loc[near.dev.idxmin()]
    a = g[(g.setting == st) & (g["mode"] == "adaptive") & (g.gamma == 2.0)].iloc[0]
    orc.append({"setting": st, "oracle_gamma": best.gamma, "oracle_success": best.success, "oracle_dev": best.dev,
                "fid_oracle_gamma": fid.gamma, "fid_oracle_success": fid.success, "fid_oracle_dev": fid.dev,
                "adaptive2_success": a.success, "adaptive2_dev": a.dev})
orc = pd.DataFrame(orc)
orc.round(3).to_csv(out / "oracle_table.csv", index=False)
m = orc.mean(numeric_only=True)
print(f"\noracle (best fixed gamma per setting): success {m.oracle_success:.3f}, dev {m.oracle_dev:.1f} | "
      f"within-5-point oracle: {m.fid_oracle_success:.3f}, dev {m.fid_oracle_dev:.1f} | "
      f"adaptive c=2: {m.adaptive2_success:.3f}, dev {m.adaptive2_dev:.1f} "
      f"({100*m.adaptive2_success/m.oracle_success:.0f}% of oracle success)")
