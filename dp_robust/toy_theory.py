"""Why partial diffusion removes tremor but keeps bias: a linear-Gaussian account, checked on the real copilot.

Theory. Let a plan chunk x (normalised, flattened) have prior N(mu, S) and the command be x + e. Noising to
step k gives x_k / sqrt(abar_k) = x + e + sigma_k * eps with sigma_k^2 = (1 - abar_k) / abar_k. Exact reverse
diffusion from step k samples the posterior p(x0 | x_k), whose mean is
        mu + W_k (x + e - mu),     W_k = S (S + sigma_k^2 I)^-1,
i.e. a Wiener filter in the eigenbasis of S: the component of e along eigenvector i survives with gain
g_i(k) = s_i^2 / (s_i^2 + sigma_k^2). Two consequences:
  * white (tremor-like) error spreads its energy evenly over all directions, most of which have small prior
    variance s_i^2, so it is removed once sigma_k exceeds those s_i -- at small k. Choosing sigma_k equal to the
    tremor level is the MMSE (Wiener) choice, which motivates the adaptive rule sigma_k ~ c * rho_t.
  * a constant offset over the chunk lies along the smooth, high-variance directions of plausible plans, so
    its gain stays near 1 until sigma_k reaches the largest s_i -- the level at which the operator's intent is
    erased as well. Bias therefore has to be estimated and subtracted explicitly.

Experiment. (A) eigen-spectrum of Push-T demonstration chunks and how tremor / bias energy distributes over it;
(B) the retained fraction of an injected tremor and bias after partial diffusion with the real copilot, at
several k, against the Wiener prediction computed from the copilot's own local plan covariance.

usage: python toy_theory.py --copilot-ckpt CKPT --zarr data/pusht/pusht_cchi_v7_replay.zarr --out DIR
"""
import argparse, os, pathlib, sys
os.environ.setdefault("USE_FLAX", "NO")
import numpy as np, pandas as pd, torch, zarr

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from eval_robust import load_policy                       # noqa: E402
from shared_autonomy import copilot_denoise, _copilot_setup  # noqa: E402


def windows(zpath, To, T, n, rng):
    z = zarr.open(zpath, "r")
    act = z["data/action"][:]; kp = z["data/keypoint"][:]; st = z["data/state"][:]
    obs = np.concatenate([kp.reshape(len(kp), -1), st[:, :2]], 1)
    ends = z["meta/episode_ends"][:]; starts = np.r_[0, ends[:-1]]
    idx = [s + j for s, e in zip(starts, ends) for j in range(0, e - s - T)]
    pick = rng.choice(idx, size=n, replace=False)
    return (np.stack([obs[i:i + To] for i in pick]).astype(np.float32),
            np.stack([act[i:i + T] for i in pick]).astype(np.float32))


def errors(kind, shape, mag, rng):
    """Equal-energy errors in normalised action units: tremor = iid per element, bias = constant per chunk."""
    B, T, D = shape
    if kind == "tremor":
        return rng.normal(0, mag, size=shape).astype(np.float32)
    v = rng.normal(size=(B, 1, D)); v = v / np.linalg.norm(v, axis=-1, keepdims=True)
    return np.repeat(mag * np.sqrt(D) * v, T, 1).astype(np.float32)   # |e_t| = mag * sqrt(D), as tremor


def wiener_gain(S, e, sig2):
    """Mean retained fraction <W e, e>/<e, e> for prior covariance S (per sample) and noise level sig2."""
    w, V = np.linalg.eigh(S)
    w = np.clip(w, 0, None)
    p = (V.T @ e.T) ** 2                                   # energy of each error along each eigvec
    g = w / (w + sig2)
    return float((g[:, None] * p).sum() / p.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--copilot-ckpt", required=True)
    ap.add_argument("--zarr", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--mag", type=float, default=0.08, help="error RMS per element, normalised units")
    ap.add_argument("--ks", default="1,2,4,8,12,20,30,45,65,99")
    ap.add_argument("--cov-states", type=int, default=12)
    ap.add_argument("--cov-samples", type=int, default=48)
    a = ap.parse_args()
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(os.cpu_count() or 2)
    pol, _ = load_policy(a.copilot_ckpt, device="cpu")
    To, T = pol.n_obs_steps, pol.horizon
    rng = np.random.default_rng(0)
    obs, act = windows(a.zarr, To, T, a.n, rng)
    na = pol.normalizer["action"]
    nact = na.normalize(torch.from_numpy(act)).numpy()
    abar = pol.noise_scheduler.alphas_cumprod.numpy()
    sig2 = (1 - abar) / abar

    # ---------------------------------------------------------------- (A) demonstration chunk spectrum
    _, act_all = windows(a.zarr, To, T, 4000, np.random.default_rng(1))
    X = na.normalize(torch.from_numpy(act_all)).numpy()
    X = X - X[:, :1]                                         # relative to the current action
    X = X.reshape(len(X), -1)
    S_demo = np.cov(X.T)
    w, V = np.linalg.eigh(S_demo); order = np.argsort(w)[::-1]; w, V = w[order], V[:, order]
    e_tr = errors("tremor", (2000, T, 2), a.mag, rng).reshape(2000, -1)
    e_bi = errors("bias", (2000, T, 2), a.mag, rng).reshape(2000, -1)
    frac = lambda e: ((V.T @ e.T) ** 2).sum(1) / ((V.T @ e.T) ** 2).sum()
    spec = pd.DataFrame({"eig": np.arange(1, len(w) + 1), "prior_var": w,
                         "tremor_energy": frac(e_tr), "bias_energy": frac(e_bi)})
    spec.to_csv(out / "spectrum.csv", index=False)
    print(f"(A) top-2 eigvecs hold {100*w[:2].sum()/w.sum():.1f}% of plan variance, "
          f"{100*spec.bias_energy[:2].sum():.1f}% of bias energy, {100*spec.tremor_energy[:2].sum():.1f}% of tremor energy")

    # ---------------------------------------------------------------- (B) local plan covariance of the copilot
    ci = rng.choice(a.n, size=a.cov_states, replace=False)
    S_loc = []
    for i in ci:
        o = torch.from_numpy(np.repeat(obs[i:i + 1], a.cov_samples, 0))
        torch.manual_seed(int(i))
        with torch.no_grad():
            smp = pol.predict_action({"obs": o})["action_pred"]
        S_loc.append(np.cov(na.normalize(smp).numpy().reshape(a.cov_samples, -1).T))
    S_loc = np.mean(S_loc, 0)                                # average local covariance (32 x 32)

    # ---------------------------------------------------------------- (B) retained fraction on the real copilot
    rows = []
    o_t = torch.from_numpy(obs)
    for kind in ("tremor", "bias"):
        e = errors(kind, nact.shape, a.mag, np.random.default_rng(7))
        cmd_c = na.unnormalize(torch.from_numpy(nact)).float()
        cmd_e = na.unnormalize(torch.from_numpy(nact + e)).float()
        for k in [int(x) for x in a.ks.split(",")]:
            g = k / 99
            res = []
            for cmd in (cmd_c, cmd_e):
                torch.manual_seed(123)
                gen = torch.Generator().manual_seed(456)
                with torch.no_grad():
                    res.append(na.normalize(copilot_denoise(pol, o_t, cmd, g, gen, "self")).numpy())
            d = (res[1] - res[0]).reshape(a.n, -1); ef = e.reshape(a.n, -1)
            retained = float((d * ef).sum() / (ef * ef).sum())
            intent_loss = float(np.sqrt(((res[0] - nact) ** 2).mean()))
            rows.append({"error": kind, "k": k, "sigma_k": float(np.sqrt(sig2[k])), "retained": retained,
                         "wiener_local": wiener_gain(S_loc, ef, sig2[k]),
                         "wiener_demo": wiener_gain(S_demo, ef, sig2[k]), "intent_loss_rms": intent_loss})
            print(f"(B) {kind:6s} k={k:3d} sigma={np.sqrt(sig2[k]):.3f} retained={retained:.2f} "
                  f"wiener(local)={rows[-1]['wiener_local']:.2f} intent_loss={intent_loss:.3f}", flush=True)
    pd.DataFrame(rows).to_csv(out / "retention.csv", index=False)
    print("wrote", out)


if __name__ == "__main__":
    main()
