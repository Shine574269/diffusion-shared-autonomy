"""BlockPush figure: success and intent success against the diffusion ratio, pooled over tremor 5/10/20 mm,
for plain partial diffusion and with intent-anchored selection (best of N=8).
usage: python plot_blockpush.py BP_DIR R5_DIR OUT.png [R6_DIR R8_DIR]
With R6_DIR and R8_DIR the gamma = 0.2 / 0.4 points pool the repeat runs and show the range of run means."""
import sys, glob, pathlib
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

bp, r5, out = sys.argv[1], sys.argv[2], sys.argv[3]
d = pd.concat([pd.read_csv(f) for f in glob.glob(f"{bp}/sweep_bp_*.csv")])
d = d[(d["mode"] == "diffusion") & (d.tremor_mm > 0)]
s = pd.concat([pd.read_csv(f) for f in glob.glob(f"{r5}/sweep_bp_sel_*.csv")])
s = s[s.tremor_mm > 0]
d["run"] = "0"; s["run"] = "0"
if len(sys.argv) > 5:
    r6, r8 = sys.argv[4], sys.argv[5]
    k8 = pd.read_csv(f"{r6}/sweep_bp_k8t.csv"); k8["run"] = "0b"
    k1 = pd.read_csv(f"{r6}/sweep_bp_k1t.csv"); k1["run"] = "0b"
    extra = [k8, k1]
    for f in glob.glob(f"{r8}/sweep_bp_r8_*.csv"):
        e = pd.read_csv(f); e["run"] = f.split("_s")[-1][:-4]; extra.append(e)
    e = pd.concat(extra); e = e[e.tremor_mm > 0]
    d = pd.concat([d, e[e["mode"] == "diffusion"]]); s = pd.concat([s, e[e["mode"] == "select"]])
G = [0, 0.05, 0.1, 0.2, 0.4, 0.6, 1.0]
lab = ["0\n(operator)", "0.05", "0.1", "0.2", "0.4", "0.6", "1"]
TEXT, TEXT2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
CD, CS = "#257de0", "#f47230"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "axes.edgecolor": TEXT2,
                     "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2})
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4), dpi=200, sharey=True)
x = np.arange(len(G))
for a, col, t in zip(ax, ["success", "intent_success"], ["(a) Task success", "(b) Done the way the operator intended"]):
    yd = [d[d.gamma == g][col].mean() * 100 for g in G]
    ys = [s[s.gamma == g][col].mean() * 100 if g in s.gamma.values else np.nan for g in G]
    a.plot(x, yd, color=CD, marker="o", ms=4.5, lw=1.8, label="partial diffusion")
    a.plot(x, ys, color=CS, marker="s", ms=4.5, lw=1.8, label="+ intent selection (N = 8, ours)")
    for frame, colr, dx in ((d, CD, -0.06), (s, CS, 0.06)):
        for i, g in enumerate(G):
            sub = frame[(frame.gamma == g) & frame.run.isin(["0", "1", "2", "3"])]
            if sub.run.nunique() > 1:
                m = sub.groupby("run")[col].mean() * 100
                a.vlines(i + dx, m.min(), m.max(), color=colr, lw=3, alpha=0.45)
    a.set_xticks(x, lab); a.set_xlabel(r"Diffusion ratio $\gamma$  ($\gamma=1$: copilot alone for plain diffusion)")
    a.set_ylim(-3, 103); a.grid(True, color=GRID, lw=0.8); a.set_axisbelow(True)
    for sp in ("top", "right"): a.spines[sp].set_visible(False)
    a.set_title(t, loc="left", fontweight="bold", color=TEXT)
ax[1].axhline(25, color=TEXT2, ls=":", lw=1.2)
ax[1].text(1.05, 28, "chance (1 of 4)", color=TEXT2, fontsize=8, ha="left")
ax[0].set_ylabel("Episodes (%)"); ax[0].legend(frameon=False, fontsize=8.5, loc="center right")
fig.tight_layout(); fig.savefig(out, bbox_inches="tight", facecolor="white"); print("ok")
