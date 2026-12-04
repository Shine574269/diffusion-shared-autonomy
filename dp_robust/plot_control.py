"""Control-experiment figure: success and deviation-from-intent vs gamma, for three
(operator, future-obs) variants, under no error / tremor 40 px / bias 80 px."""
import sys, glob, pathlib
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

v1d, v2d, out = map(pathlib.Path, sys.argv[1:4])
v1 = pd.concat([pd.read_csv(f) for f in glob.glob(str(v1d / "sweep_*.csv"))])
v1["operator"], v1["future_obs"] = "transformer", "hold"
v2 = pd.concat([pd.read_csv(f) for f in glob.glob(str(v2d / "sweep_ctl_*.csv"))])
d = pd.concat([v1[v1.latency == 0], v2])

TEXT, TEXT2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
VARIANTS = [  # (operator, future_obs, label, colour, marker, linestyle)
    ("transformer", "hold", "Transformer operator, held future obs (run 1)", "#8c8c8c", "o", "--"),
    ("transformer", "self", "Transformer operator, copilot-predicted future obs", "#257de0", "s", "-"),
    ("cnn_self", "self", "Copilot's own policy as operator (on-distribution)", "#f47230", "^", "-"),
]
CONDS = [("No error", 0, 0), ("Tremor 40 px", 40, 0), ("Bias 80 px", 0, 80)]
GAMMAS = [0, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0]


def wilson(k, n, z=1.96):
    p = k / n; den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "axes.edgecolor": TEXT2,
                     "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2})
fig, axes = plt.subplots(2, 3, figsize=(12, 6.6), dpi=200, sharex=True)
rows = []
for c, (title, tr, bi) in enumerate(CONDS):
    a_s, a_d = axes[0, c], axes[1, c]
    for ax in (a_s, a_d):
        ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
        for s in ("top", "right"): ax.spines[s].set_visible(False)
    for op, fo, lab, col, mk, ls in VARIANTS:
        s = d[(d.operator == op) & (d.future_obs == fo) & (d.tremor == tr) & (d.bias == bi)]
        g = s.groupby("gamma").agg(k=("success", "sum"), n=("success", "size"),
                                   dev=("fidelity_intent", "mean"),
                                   dsd=("fidelity_intent", "std")).reindex(GAMMAS).reset_index()
        lo, hi = wilson(g.k.values, g.n.values); p = g.k / g.n; xs = np.arange(len(g))
        a_s.fill_between(xs, lo * 100, hi * 100, color=col, alpha=0.12, lw=0)
        a_s.plot(xs, p * 100, color=col, ls=ls, lw=2, marker=mk, ms=5.5, mec="white", mew=1, label=lab)
        se = g.dsd / np.sqrt(g.n)
        a_d.fill_between(xs, g.dev - 1.96 * se, g.dev + 1.96 * se, color=col, alpha=0.15, lw=0)
        a_d.plot(xs, g.dev, color=col, ls=ls, lw=2, marker=mk, ms=5.5, mec="white", mew=1, label=lab)
        for i, r in g.iterrows():
            rows.append((title, op, fo, r.gamma, int(r.n), p[i], lo[i], hi[i], r.dev))
    a_s.set_title(title, loc="left", fontsize=10.5, color=TEXT, fontweight="bold")
    a_s.set_ylim(-3, 100)
    a_d.set_xticks(range(len(GAMMAS))); a_d.set_xticklabels(["0", ".05", ".1", ".2", ".4", ".6", ".8", "1"])
    a_d.set_xlabel("Assistance level γ (ordinal spacing)")
axes[0, 0].set_ylabel("Task success (%)\n95% Wilson CI, n = 200")
axes[1, 0].set_ylabel("Deviation from operator's\nerror-free intent (px)")
for c in range(3):
    axes[1, c].set_ylim(0, 80)
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.04))
# fig.text(0.01, 1.0, "Control experiment: what sets the γ-fidelity trade-off?", fontsize=12, fontweight="bold", color=TEXT)
fig.tight_layout(rect=(0, 0.04, 1, 0.97))
fig.savefig(out, bbox_inches="tight", facecolor="white")
pd.DataFrame(rows, columns=["condition", "operator", "future_obs", "gamma", "n", "success", "ci_lo", "ci_hi",
                            "dev_intent_px"]).round(3).to_csv(out.with_suffix(".csv"), index=False)
print("wrote", out)
