"""Core figure: assistance level gamma vs task success and vs fidelity to the operator's intent."""
import sys, pathlib
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

res = pathlib.Path(sys.argv[1]); out = pathlib.Path(sys.argv[2])
d = pd.concat([pd.read_csv(res / f) for f in ["sweep_tremor.csv", "sweep_latency.csv", "sweep_bias.csv"]])

TEXT, TEXT2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
SERIES = [  # (label, filter, colour, marker)
    ("No error",           dict(tremor=0, bias=0, latency=0),  "#8c8c8c", "o"),
    ("Tremor 40 px",       dict(tremor=40, bias=0, latency=0), "#257de0", "s"),
    ("Bias 80 px",         dict(tremor=0, bias=80, latency=0), "#f47230", "^"),
    ("Latency 8 steps",    dict(tremor=0, bias=0, latency=8),  "#00b894", "D"),
]


def wilson(k, n, z=1.96):
    p = k / n; den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": TEXT2,
                     "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.3), dpi=200)
for ax in (a1, a2):
    ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)

rows = []
for lab, f, col, mk in SERIES:
    s = d[(d.tremor == f["tremor"]) & (d.bias == f["bias"]) & (d.latency == f["latency"])]
    g = s.groupby("gamma").agg(k=("success", "sum"), n=("success", "size"),
                               dev=("fidelity_intent", "mean")).reset_index()
    g["p"] = g.k / g.n
    lo, hi = wilson(g.k.values, g.n.values)
    xs = np.arange(len(g))                       # gamma levels equally spaced (ordinal axis)
    a1.fill_between(xs, lo * 100, hi * 100, color=col, alpha=0.12, lw=0)
    a1.plot(xs, g.p * 100, color=col, lw=2, marker=mk, ms=6, mec="white", mew=1.2, label=lab)
    a2.plot(g.dev, g.p * 100, color=col, lw=2, marker=mk, ms=6, mec="white", mew=1.2, label=lab)
    a2.errorbar(g.dev, g.p * 100, yerr=[(g.p - lo) * 100, (hi - g.p) * 100], fmt="none", ecolor=col, alpha=0.5, lw=1)
    # label the gamma=0 end and the gamma=1 end in panel b
    r0, r1 = g.iloc[0], g.iloc[-1]
    a2.annotate("γ=0", (r0.dev, r0.p * 100), xytext=(-8, 9) if r0.dev > 40 else (6, -12), textcoords="offset points", fontsize=8, color=TEXT2)
    for _, r in g.iterrows():
        rows.append((lab, r.gamma, r.n, r.p, lo[_], hi[_], r.dev))


a1.set_xlabel("Assistance level γ  (0 = operator only, 1 = copilot only; ordinal spacing)")
a1.set_ylabel("Task success (%)  ·  95% Wilson CI, n = 200")
a1.set_ylim(-3, 100)
a1.set_xticks(range(8)); a1.set_xticklabels(["0", ".05", ".1", ".2", ".4", ".6", ".8", "1"])
a1.legend(frameon=False, fontsize=8.5, loc="lower right")
a1.set_title("a   Success vs assistance level", loc="left", fontsize=11, color=TEXT, fontweight="bold")

a2.set_xlabel("Mean deviation from the operator's error-free intent (px)")
a2.set_ylabel("Task success (%)")
a2.set_ylim(-3, 100)
a2.set_title("b   Success vs fidelity to operator intent", loc="left", fontsize=11, color=TEXT, fontweight="bold")
a2.legend(frameon=False, fontsize=8.5, loc="center right")
fig.text(0.01, -0.02, "Push-T, operator = Transformer Diffusion Policy + error model, copilot = CNN Diffusion Policy "
         "(partial diffusion, Yoneda et al. 2023). 200 episodes per point.", fontsize=7.5, color=TEXT2)
fig.tight_layout()
fig.savefig(out, bbox_inches="tight", facecolor="white")
pd.DataFrame(rows, columns=["series", "gamma", "n", "success", "ci_lo", "ci_hi", "dev_intent_px"]).round(3) \
  .to_csv(out.with_suffix(".csv"), index=False)
print("wrote", out)
