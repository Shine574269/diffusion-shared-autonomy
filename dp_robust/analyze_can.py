"""Can (robomimic) analysis, same layout as the Push-T round-3 analysis.
usage: python analyze_can.py CAN_DIR OUT_DIR

Original Push-T doc:
Round-3 analysis: fixed-gamma partial diffusion (fine grid, copilot-predicted future obs) vs
baselines (low-pass filter, linear blending) vs the error-decomposed adaptive copilot.

usage: python analyze_round3.py RUN1_DIR ROUND3_DIR OUT_DIR
Writes OUT_DIR/can_table.csv, can_overall.csv, fig_pareto.png (+ .csv).
gamma = 0 (operator only) and gamma = 1 (copilot only) are taken from run 1, where they do not depend
on the future-obs choice.
"""
import sys, glob, pathlib
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

can, out = map(pathlib.Path, sys.argv[1:3])
out.mkdir(parents=True, exist_ok=True)


def setting(r):
    if r.tremor > 0: return f"Tremor {r.tremor*100:g} cm"
    if r.bias > 0: return f"Bias {r.bias*100:g} cm"
    return "No error"


d = pd.concat([pd.read_csv(f) for f in glob.glob(str(can / "*.csv"))], ignore_index=True)
d = d.rename(columns={"fidelity_intent_cm": "fidelity_intent"})
d.loc[(d["mode"] == "diffusion") & (d.gamma == 0), "mode"] = "operator"
d.loc[(d["mode"] == "diffusion") & (d.gamma == 1), "mode"] = "copilot"
d["max_reward"] = d["success"].astype(float)
d["setting"] = d.apply(setting, axis=1)

LABEL = {"operator": "Operator only", "copilot": "Copilot only", "diffusion": "Partial diffusion (fixed γ)",
         "lowpass": "Low-pass filter", "blend": "Linear blending", "adaptive": "Adaptive (ours)"}
g = (d.groupby(["setting", "mode", "gamma"])
       .agg(n=("success", "size"), success=("success", "mean"), score=("max_reward", "mean"),
            dev=("fidelity_intent", "mean"), gamma_eff=("gamma_eff", "mean")).reset_index())
g.round(3).to_csv(out / "can_table.csv", index=False)

# one knob for every operator: mean success / deviation over all ten error settings
overall = (g.groupby(["mode", "gamma"]).agg(settings=("setting", "nunique"), success=("success", "mean"),
                                            worst_success=("success", "min"), dev=("dev", "mean"))
             .reset_index().sort_values("success", ascending=False))
overall.round(3).to_csv(out / "can_overall.csv", index=False)
print(overall.round(3).to_string(index=False))

# ---------------------------------------------------------------- Pareto figure
TEXT, TEXT2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
STYLE = {"diffusion": ("#257de0", "o", "-"), "adaptive": ("#f47230", "*", "none"),
         "blend": ("#00b894", "s", "-"), "lowpass": ("#f2a600", "D", "-")}   # categorical slots 1-4 in order
PANELS = ["No error", "Tremor 4 cm", "Bias 4 cm"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "axes.edgecolor": TEXT2,
                     "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2})
fig, axes = plt.subplots(1, 3, figsize=(11, 3.9), dpi=200, sharey=True)
for ax, st in zip(axes, PANELS):
    ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    s = g[g.setting == st]
    ends = s[s["mode"].isin(["operator", "copilot"])]
    for m, (col, mk, ls) in STYLE.items():
        q = s[s["mode"] == m].sort_values("gamma")
        if q.empty: continue
        if m == "diffusion":   # join the curve to its gamma = 0 and gamma = 1 end points
            q = pd.concat([ends[ends["mode"] == "operator"], q, ends[ends["mode"] == "copilot"]])
        ax.plot(q.dev, q.success * 100, color=col, marker=mk, ls=ls, lw=1.8,
                ms=11 if m == "adaptive" else 5.5, mec="white", mew=1, label=LABEL[m])
    for _, r in ends.iterrows():
        ax.annotate("operator" if r["mode"] == "operator" else "copilot", (r.dev, r.success * 100),
                    xytext=(5, -10), textcoords="offset points", fontsize=7.5, color=TEXT2)
    ax.set_title(st, loc="left", fontsize=10.5, color=TEXT, fontweight="bold")
    ax.set_xlabel("Deviation from operator intent (cm)")
axes[0].set_ylabel("Task success (%)")
axes[0].set_ylim(-3, 100)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.06))
# fig.text(0.01, 1.0, "Robomimic Can: success vs fidelity (up and to the left is better)", fontsize=12, fontweight="bold", color=TEXT)
fig.tight_layout(rect=(0, 0.05, 1, 0.95))
fig.savefig(out / "fig_pareto_can.png", bbox_inches="tight", facecolor="white")
g[g.setting.isin(PANELS)].round(3).to_csv(out / "fig_pareto_can.csv", index=False)
print("wrote", out)
