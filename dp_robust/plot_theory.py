"""Figure for the linear-Gaussian account: (a) energy of plan variance / tremor / bias along the eigenvectors of
the demonstration chunk covariance; (b) retained fraction of an equal-energy tremor and bias after partial
diffusion with the real copilot, against the Wiener prediction. usage: python plot_theory.py THEORY_DIR"""
import sys, pathlib
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = pathlib.Path(sys.argv[1])
sp = pd.read_csv(d / "spectrum.csv"); rt = pd.read_csv(d / "retention.csv")
TEXT, TEXT2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
C = {"tremor": "#257de0", "bias": "#f47230", "plan": "#8a8a8a"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "axes.edgecolor": TEXT2,
                     "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2})
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4), dpi=200)
for a in ax:
    a.grid(True, color=GRID, lw=0.8); a.set_axisbelow(True)
    for s in ("top", "right"): a.spines[s].set_visible(False)
n = 12
x = sp.eig[:n]
ax[0].plot(x, np.cumsum(sp.prior_var / sp.prior_var.sum())[:n] * 100, color=C["plan"], marker="o", ms=4, lw=1.8, label="plan variance")
ax[0].plot(x, np.cumsum(sp.bias_energy)[:n] * 100, color=C["bias"], marker="s", ms=4, lw=1.8, label="bias energy")
ax[0].plot(x, np.cumsum(sp.tremor_energy)[:n] * 100, color=C["tremor"], marker="D", ms=4, lw=1.8, label="tremor energy")
ax[0].set_xlabel("Leading eigenvectors of the plan covariance"); ax[0].set_ylabel("Cumulative share (%)")
ax[0].set_ylim(0, 102); ax[0].set_xticks(range(1, n + 1, 2))
ax[0].set_title("(a) Where each error lies", loc="left", fontweight="bold", color=TEXT)
ax[0].legend(frameon=False, fontsize=8.5, loc="center right")
r = rt[rt.k < 99]
for e in ("tremor", "bias"):
    q = r[r.error == e]
    ax[1].plot(q.sigma_k, q.retained * 100, color=C[e], marker="o", ms=5, lw=1.8, label=f"{e}: copilot")
    ax[1].plot(q.sigma_k, q.wiener_local * 100, color=C[e], ls="--", lw=1.4, label=f"{e}: Wiener prediction")
ax[1].set_xscale("log"); ax[1].set_xlabel(r"Noise level $s_k=\sqrt{(1-\bar\alpha_k)/\bar\alpha_k}$ (normalised action units)")
ax[1].set_ylabel("Error retained after denoising (%)"); ax[1].set_ylim(0, 100)
ax[1].set_title("(b) Partial diffusion as a Wiener filter", loc="left", fontweight="bold", color=TEXT)
ax[1].legend(frameon=False, fontsize=8, loc="upper right")
fig.tight_layout(); fig.savefig(d / "fig_theory.png", bbox_inches="tight", facecolor="white")
print("wrote", d / "fig_theory.png")
