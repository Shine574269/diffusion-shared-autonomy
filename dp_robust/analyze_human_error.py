"""Measure the structure of a real operator's error against the copilot, from unassisted teleoperation logs.

Input: steps.csv written by teleop_pusht_sa.py (mode 'none', no perturbation), which logs the mouse command
and the copilot's observation at every 10 Hz tick. For a sample of ticks t, the operator's command chunk is
taken in hindsight as the mouse positions actually commanded at t-1 ... t+14, and compared with K plans the
copilot draws for the same observation. Against the closest plan (to discount legitimate differences of
strategy), the residual over the 8 ticks that would be executed is split as in the adaptive copilot:
    persistent part  = its chunk mean; its persistence across ticks (lag-1 autocorrelation at 0.8 s) tells
                       bias from noise
    high-frequency   = within-chunk RMS around that mean (tremor-like)
    lag              = shift (0-7 ticks) of the command that best aligns its shape with the plan
The same numbers for the simulated operator of the paper with known injected errors (--calibrate) give the
reference the human values are read against.

usage: python analyze_human_error.py --steps study_data/P00/steps.csv --copilot-ckpt models/copilot_cnn.pt
       python analyze_human_error.py --calibrate --copilot-ckpt ... --operator-ckpt ...   (simulated reference)
"""
import argparse, os, pathlib, sys
os.environ.setdefault("USE_FLAX", "NO")
import numpy as np, pandas as pd, torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
from eval_robust import load_policy   # noqa: E402

H, MAXLAG = 8, 7


def stats(chunks, plans, start):
    """chunks (N,T,2) px, plans (N,K,T,2) px -> per-tick persistent vector, hf rms, lag (vs the closest plan)."""
    N, K = plans.shape[:2]
    win = slice(start, start + H)
    d = ((chunks[:, None, win] - plans[:, :, win]) ** 2).sum(-1).mean(-1)          # (N,K)
    best = plans[np.arange(N), d.argmin(1)]                                          # (N,T,2)
    res = chunks[:, win] - best[:, win]
    m = res.mean(1)
    hf = np.sqrt(((res - m[:, None]) ** 2).sum(-1).mean(1))
    cost = []
    for s in range(MAXLAG + 1):
        r = chunks[:, start + s:start + s + H] - best[:, win]
        r = r - r.mean(1, keepdims=True)
        cost.append((r ** 2).sum(-1).mean(1))
    lag = np.stack(cost, 1).argmin(1)
    return m, hf, lag


def plans_for(pol, obs, K, seed=0):
    """obs (N,To,Do) raw -> K copilot plans each (N,K,T,2) raw px."""
    out = []
    g = torch.Generator().manual_seed(seed)
    for k in range(K):
        torch.manual_seed(seed * 1000 + k)
        with torch.no_grad():
            out.append(pol.predict_action({"obs": torch.from_numpy(obs)})["action_pred"].numpy())
    return np.stack(out, 1)


def summarise(name, m, hf, lag, tick_gap):
    mag = np.linalg.norm(m, axis=1)
    # persistence of the chunk-mean residual 8 ticks (0.8 s) later, within the same trial
    lag8 = max(1, int(round(8 / tick_gap)))
    a, b = m[:-lag8].ravel(), m[lag8:].ravel()
    rho = float(np.corrcoef(a, b)[0, 1]) if len(a) > 4 else np.nan
    return {"source": name, "ticks": len(hf), "hf_rms_px_median": float(np.median(hf)),
            "persistent_px_median": float(np.median(mag)), "persistence_corr_0.8s": rho,
            "lag_ticks_median": float(np.median(lag)), "lag_ticks_mean": float(lag.mean())}


def human(a, pol):
    df = pd.read_csv(a.steps)
    df = df[(df["mode"] == "none") & (df.tremor == 0) & (df.bias == 0)]
    To, T = pol.n_obs_steps, pol.horizon
    obs_cols = [c for c in df.columns if c.startswith("obs")]
    rows = []
    for (blk, tr), g in df.groupby(["block", "trial"]):
        g = g.sort_values("step")
        cmd = g[["mouse_x", "mouse_y"]].to_numpy(); obs = g[obs_cols].to_numpy(np.float32)
        idx = list(range(To - 1, len(g) - (T - To + 1), a.every))
        if not idx:
            continue
        ch = np.stack([cmd[i - To + 1:i - To + 1 + T] for i in idx])
        ob = np.stack([obs[i - To + 1:i + 1] for i in idx])
        pl = plans_for(pol, ob, a.k)
        m, hf, lag = stats(ch, pl, To - 1)
        rows.append((m, hf, lag))
    m = np.concatenate([r[0] for r in rows]); hf = np.concatenate([r[1] for r in rows])
    lag = np.concatenate([r[2] for r in rows])
    return summarise(f"human {pathlib.Path(a.steps).parent.name}", m, hf, lag, a.every)


def calibrate(a, pol):
    """Simulated operator (the paper's Transformer policy) with known errors, rolled out with no assistance;
    its executed commands are analysed exactly like the human's."""
    from diffusion_policy.env.pusht.pusht_keypoints_env import PushTKeypointsEnv
    op, _ = load_policy(a.operator_ckpt, device="cpu")
    To, T = pol.n_obs_steps, pol.horizon
    kp = PushTKeypointsEnv.genenerate_keypoint_manager_params()
    out = []
    for name, tremor, bias, lat in [("sim: no error", 0, 0, 0), ("sim: tremor 20 px", 20, 0, 0),
                                    ("sim: bias 40 px", 0, 40, 0), ("sim: latency 4", 0, 0, 4)]:
        ms, hfs, lags = [], [], []
        for s in range(a.calib_episodes):
            rng = np.random.default_rng(s)
            env = PushTKeypointsEnv(legacy=True, keypoint_visible_rate=1.0, agent_keypoints=False, **kp)
            env.seed(100000 + s); o = env.reset(); Do = o.shape[0] // 2
            hist = [o] * (To + lat); cmd_log, obs_log = [], []
            th = rng.uniform(0, 2 * np.pi); bv = bias * np.array([np.cos(th), np.sin(th)])
            chunk, k = None, 8
            for t in range(a.calib_steps):
                if k >= 8:
                    arr = np.stack(hist[len(hist) - To - lat:len(hist) - lat])
                    torch.manual_seed(s * 7 + t)
                    with torch.no_grad():
                        chunk = op.predict_action({"obs": torch.from_numpy(arr[None, :, :Do].astype(np.float32)),
                                                   "obs_mask": torch.from_numpy(arr[None, :, Do:] > 0.5)})["action_pred"][0].numpy()
                    k = 0
                c = chunk[To - 1 + k] + bv + (rng.normal(0, tremor, 2) if tremor else 0); k += 1
                obs_log.append(hist[-1][:Do].astype(np.float32)); cmd_log.append(c)
                o, r, d, _ = env.step(np.clip(c, 0, 512)); hist.append(o)
                if d:
                    break
            cmd = np.array(cmd_log); obs = np.array(obs_log)
            idx = list(range(To - 1, len(cmd) - (T - To + 1), a.every))
            if not idx:
                continue
            ch = np.stack([cmd[i - To + 1:i - To + 1 + T] for i in idx])
            ob = np.stack([obs[i - To + 1:i + 1] for i in idx])
            m, hf, lag = stats(ch, plans_for(pol, ob, a.k), To - 1)
            ms.append(m); hfs.append(hf); lags.append(lag)
        out.append(summarise(name, np.concatenate(ms), np.concatenate(hfs), np.concatenate(lags), a.every))
        print(out[-1], flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", help="steps.csv of an unassisted session")
    ap.add_argument("--copilot-ckpt", default=str(HERE / "models" / "copilot_cnn.pt"))
    ap.add_argument("--operator-ckpt", default=str(HERE / "models" / "operator_transformer.pt"))
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--calib-episodes", type=int, default=6)
    ap.add_argument("--calib-steps", type=int, default=200)
    ap.add_argument("--every", type=int, default=2, help="analyse every n-th tick")
    ap.add_argument("--k", type=int, default=8, help="copilot plans per tick")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    torch.set_num_threads(os.cpu_count() or 2)
    pol, _ = load_policy(a.copilot_ckpt, device="cpu")
    rows = calibrate(a, pol) if a.calibrate else [human(a, pol)]
    df = pd.DataFrame(rows)
    print(df.round(3).to_string(index=False))
    if a.out:
        df.to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
