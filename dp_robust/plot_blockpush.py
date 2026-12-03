"""BlockPush figure: task success and intent success against the diffusion ratio, per tremor level.
usage: python plot_blockpush.py BP_DIR"""
import sys, glob, pathlib
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = pathlib.Path(sys.argv[1])
df = pd.concat([pd.read_csv(f) for f in glob.glob(str(d / "sweep_bp_*.csv"))])
df = df[df["mode"] == "diffusion"]
G = [0, 0.05, 0.1, 0.2, 0.4, 0.6, 1.0]
lab = ["0\n(operator)", "0.05", "0.1", "0.2", "0.4", "0.6", "1\n(copilot)"]
C = ["#1f1f1f", "#257de0", "#f47230", "#00b894"]
TEXT, TEXT2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "axes.edgecolor": TEXT2,
                     "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2})
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4), dpi=200, sharey=True)
x = np.arange(len(G))
for i, tr in enumerate([0, 5, 10, 20]):
    s = df[df.tremor_mm == tr].groupby("gamma")
    for a, col in zip(ax, ["success", "intent_success"]):
        y = [s[col].mean().get(g, np.nan) * 100 for g in G]
        a.plot(x, y, color=C[i], marker="o", ms=4.5, lw=1.8, label="no tremor" if tr == 0 else f"tremor {tr} mm")
for a, t in zip(ax, ["(a) Task success", "(b) Done the way the operator intended"]):
    a.set_xticks(x, lab); a.set_xlabel(r"Diffusion ratio $\gamma$"); a.set_ylim(-3, 103)
    a.grid(True, color=GRID, lw=0.8); a.set_axisbelow(True)
    for sp in ("top", "right"): a.spines[sp].set_visible(False)
    a.set_title(t, loc="left", fontweight="bold", color=TEXT)
ax[1].axhline(25, color=TEXT2, ls=":", lw=1.2)
ax[1].text(1.05, 28, "chance (1 of 4)", color=TEXT2, fontsize=8, ha="left")
ax[0].set_ylabel("Episodes (%)")
ax[0].legend(frameon=False, fontsize=8.5, loc="center right")
fig.tight_layout(); fig.savefig(d / "fig_blockpush.png", bbox_inches="tight", facecolor="white")
print("ok")
