"""Summarise the human-in-the-loop study written by teleop_pusht_sa.py.

usage: python analyze_study.py [--data study_data] [--out study_summary]

Per assistance condition (pooled over participants, and per perturbation):
    success rate with Wilson 95% interval, median time to success, final/max coverage,
    deviation of the executed action from the participant's mouse (px), mean gamma_eff, plan age,
    and the block questionnaire (median and IQR per item).
Practice trials and aborted trials are excluded. With >= 2 participants a Friedman test is reported for
per-participant success rates and each questionnaire item (scipy needed).
"""
import argparse
import pathlib

import numpy as np
import pandas as pd


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def cond_name(r):
    return "none" if r["mode"] == "none" else f"{r['mode']}:{r['knob']:g}"


def pert_name(r):
    return "none" if (r["tremor"] == 0 and r["bias"] == 0) else (
        f"tremor {r['tremor']:g}px" if r["tremor"] else f"bias {r['bias']:g}px")


def summarise(df):
    rows = []
    for key, g in df.groupby(["condition", "perturbation"]) if "perturbation" in df else df.groupby("condition"):
        n, k = len(g), int(g.success.sum())
        lo, hi = wilson(k, n)
        tts = g.loc[g.success, "time_to_success"]
        rows.append({"condition": key[0] if isinstance(key, tuple) else key,
                     "perturbation": key[1] if isinstance(key, tuple) else "all",
                     "trials": n, "success": k / n, "ci_lo": lo, "ci_hi": hi,
                     "median_time_s": tts.median() if len(tts) else np.nan,
                     "max_coverage": g.max_coverage.mean(),
                     "dev_exec_mouse_px": g.dev_exec_mouse.mean(),
                     "gamma_eff": g.gamma_eff_mean.mean(), "plan_age_ticks": g.plan_age_mean.mean(),
                     "control_hz": g.achieved_hz.mean()})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(pathlib.Path(__file__).resolve().parent / "study_data"))
    ap.add_argument("--out", default=str(pathlib.Path(__file__).resolve().parent / "study_summary"))
    a = ap.parse_args()
    data, out = pathlib.Path(a.data), pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tr = [pd.read_csv(f) for f in data.glob("*/trials.csv")]
    if not tr:
        raise SystemExit(f"no trials.csv under {data}")
    t = pd.concat(tr, ignore_index=True)
    t = t[(t.block.astype(str) != "practice") & (~t.aborted.astype(bool))].copy()
    t["condition"] = t.apply(cond_name, axis=1)
    t["perturbation"] = t.apply(pert_name, axis=1)
    print(f"{t.participant.nunique()} participants, {len(t)} trials\n")

    s_all = summarise(t.drop(columns="perturbation"))
    s_p = summarise(t)
    pd.concat([s_all, s_p]).to_csv(out / "summary_trials.csv", index=False)
    with pd.option_context("display.width", 200, "display.precision", 3):
        print("== all perturbations pooled ==\n", s_all.to_string(index=False), "\n")
        print("== by perturbation ==\n", s_p.to_string(index=False), "\n")

    rt = [pd.read_csv(f) for f in data.glob("*/ratings.csv")]
    rat = pd.concat(rt, ignore_index=True) if rt else pd.DataFrame()
    items = [c for c in ("control", "helpful", "intent", "frustration") if c in rat]
    if len(rat):
        rat["condition"] = rat.apply(cond_name, axis=1)
        q = rat.groupby("condition")[items].agg(["median", lambda x: x.quantile(.75) - x.quantile(.25)])
        q.columns = [f"{i}_{'median' if s == 'median' else 'iqr'}" for i, s in q.columns]
        q.to_csv(out / "summary_ratings.csv")
        print("== questionnaire (1-7) ==\n", q.to_string(), "\n")

    if t.participant.nunique() >= 2:
        try:
            from scipy.stats import friedmanchisquare
            per = t.groupby(["participant", "condition"]).success.mean().unstack()
            if per.shape[1] >= 3 and per.dropna().shape[0] >= 2:
                print("Friedman, per-participant success:", friedmanchisquare(*[per[c].dropna() for c in per]))
            for it in items:
                pr = rat.pivot_table(index="participant", columns="condition", values=it).dropna()
                if pr.shape[1] >= 3 and len(pr) >= 2:
                    print(f"Friedman, {it}:", friedmanchisquare(*[pr[c] for c in pr]))
        except ImportError:
            print("(scipy not installed: skipped the Friedman tests)")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        conds = list(s_all.condition)
        x = np.arange(len(conds))
        fig, ax = plt.subplots(1, 2, figsize=(8, 3))
        ax[0].bar(x, s_all.success, color="#257de0", width=0.6)
        ax[0].errorbar(x, s_all.success, yerr=[s_all.success - s_all.ci_lo, s_all.ci_hi - s_all.success],
                       fmt="none", ecolor="#333", capsize=3)
        ax[0].set_xticks(x, conds); ax[0].set_ylim(0, 1); ax[0].set_ylabel("success rate")
        ax[1].bar(x, s_all.dev_exec_mouse_px, color="#f47230", width=0.6)
        ax[1].set_xticks(x, conds); ax[1].set_ylabel("executed vs mouse (px)")
        for a_ in ax:
            a_.spines[["top", "right"]].set_visible(False)
        fig.tight_layout(); fig.savefig(out / "study_summary.png", dpi=200)
        print("figure:", out / "study_summary.png")
    except Exception as e:                                 # plotting is optional
        print("(no figure:", e, ")")


if __name__ == "__main__":
    main()
