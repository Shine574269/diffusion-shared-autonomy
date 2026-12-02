"""Diffusion shared autonomy on robomimic Can (proficient-human, low-dim, absolute end-effector pose actions).

operator: Transformer Diffusion Policy (training seed 1) + error model on the TRANSLATIONAL command (m):
            tremor  - i.i.d. Gaussian on x, y, z of every commanded pose
            bias    - constant 3-D offset of fixed length, random direction per episode
            latency - operator plans from observations d control steps old
copilot:  Transformer Diffusion Policy (training seed 0), same assistance modes as shared_autonomy.py.
Metrics: success (can placed in its bin within max_steps), deviation of the executed end-effector position
command from the operator's error-free intent (cm).
"""
import argparse, pathlib, sys, time
import numpy as np, pandas as pd, torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from eval_robust import load_policy                                  # noqa: E402
from shared_autonomy import copilot_denoise, copilot_adaptive        # noqa: E402
from robomimic_env import CanEnv                                     # noqa: E402

POS = [0, 1, 2]


def run_condition(operator, copilot, envs, seeds, tremor=0.0, bias=0.0, latency=0, gamma=0.0, mode="diffusion",
                  horizon_exec=8, max_steps=400, cond_id=0):
    To = copilot.n_obs_steps; start = To - 1
    dev = next(copilot.parameters()).device
    B = len(seeds)
    rngs = [np.random.default_rng([int(s), int(cond_id)]) for s in seeds]
    gen = torch.Generator().manual_seed(int(cond_id) * 7919 + int(seeds[0]))
    torch.manual_seed(int(cond_id) * 104729 + int(seeds[0]))
    bias_vec = []
    for r in rngs:
        v = r.normal(size=3); bias_vec.append(bias * v / np.linalg.norm(v))
    hist = []
    for env, s in zip(envs, seeds):
        o = env.reset(int(s)); hist.append([o] * (To + latency))
    success = np.zeros(B, dtype=bool); done = np.zeros(B, dtype=bool)
    dev_int = [[] for _ in range(B)]; geff = [[] for _ in range(B)]
    lp = [None] * B; ad_state = {}
    step = 0

    def obs_batch(delay):
        return torch.from_numpy(np.stack([np.stack(h[len(h) - To - delay: len(h) - delay]) for h in hist]))

    while step < max_steps and not done.all():
        with torch.no_grad():
            intent = operator.predict_action({"obs": obs_batch(latency).to(dev)})["action_pred"].cpu().numpy()
        cmd = intent.copy()
        for b in range(B):
            cmd[b][:, POS] += bias_vec[b]
            if tremor > 0:
                cmd[b][:, POS] += rngs[b].normal(0, tremor, size=(cmd.shape[1], 3))
        cmd = cmd.astype(np.float32)
        cur = obs_batch(0)
        g_now = np.full(B, np.nan)
        if mode == "diffusion":
            ex = copilot_denoise(copilot, cur, torch.from_numpy(cmd), gamma, gen).numpy(); g_now[:] = gamma
        elif mode == "blend":
            own = copilot_denoise(copilot, cur, torch.from_numpy(cmd), 1.0, gen).numpy()
            ex = (1 - gamma) * cmd + gamma * own
        elif mode == "lowpass":
            ex = cmd
        elif mode == "adaptive":
            a_t, g_now, ad_state = copilot_adaptive(copilot, cur, torch.from_numpy(cmd), gamma, ad_state,
                                                    start, horizon_exec, gen, dims=POS)
            ex = a_t.numpy()
        else:
            raise ValueError(mode)
        for k in range(horizon_exec):
            if step >= max_steps:
                break
            j = start + k
            for b, env in enumerate(envs):
                if done[b]:
                    continue
                a = ex[b, j].astype(np.float64).copy()
                if mode == "lowpass":
                    if lp[b] is not None:
                        a[POS] = gamma * a[POS] + (1 - gamma) * lp[b]
                    lp[b] = a[POS].copy()
                if k == 0 and not np.isnan(g_now[b]):
                    geff[b].append(float(g_now[b]))
                dev_int[b].append(float(np.linalg.norm(a[POS] - intent[b, j, POS])) * 100.0)   # cm
                o, s_ok = env.step(a)
                hist[b].append(o)
                if s_ok:
                    success[b] = True; done[b] = True
            step += 1
    return pd.DataFrame({"seed": seeds, "mode": mode, "tremor": tremor, "bias": bias, "latency": latency,
                         "gamma": gamma, "gamma_eff": [np.mean(x) if x else np.nan for x in geff],
                         "success": success, "fidelity_intent_cm": [np.mean(x) for x in dev_int]})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--copilot-ckpt", required=True)
    ap.add_argument("--operator-ckpt", required=True)
    ap.add_argument("--mode", default="diffusion", choices=["diffusion", "lowpass", "blend", "adaptive"])
    ap.add_argument("--settings", default="n", help="comma list: n, t<cm>, b<cm>, l<steps>")
    ap.add_argument("--gamma", default="0")
    ap.add_argument("--n-seeds", type=int, default=50)
    ap.add_argument("--start-seed", type=int, default=100000)
    ap.add_argument("--batch", type=int, default=25, help="environments simulated together")
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    if a.device.startswith("cuda"):
        torch.set_num_threads(1)
    cop, _ = load_policy(a.copilot_ckpt, device=a.device)
    op, _ = load_policy(a.operator_ckpt, device=a.device)
    op.n_action_steps = 8
    envs = [CanEnv() for _ in range(a.batch)]

    def parse(tok):
        if tok == "n": return (0.0, 0.0, 0)
        v = float(tok[1:])
        return {"t": (v / 100, 0.0, 0), "b": (0.0, v / 100, 0), "l": (0.0, 0.0, int(v))}[tok[0]]
    grid = [(*parse(t), float(g)) for t in a.settings.split(",") for g in a.gamma.split(",")]
    seeds = list(range(a.start_seed, a.start_seed + a.n_seeds))
    out = pathlib.Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    frames = [pd.read_csv(out)] if out.exists() else []          # resume: keep finished conditions
    done_keys = set()
    if frames:
        f0 = frames[0]
        done_keys = {(round(r.tremor, 6), round(r.bias, 6), int(r.latency), round(r.gamma, 6))
                     for r in f0.drop_duplicates(["tremor", "bias", "latency", "gamma"]).itertuples()
                     if (f0[(f0.tremor == r.tremor) & (f0.bias == r.bias) & (f0.latency == r.latency)
                            & (f0.gamma == r.gamma)].shape[0] >= a.n_seeds)}
    for i, (tr, bi, la, ga) in enumerate(grid):
        if (round(tr, 6), round(bi, 6), int(la), round(ga, 6)) in done_keys:
            continue
        t0 = time.time(); parts = []
        for c0 in range(0, len(seeds), a.batch):
            ss = seeds[c0:c0 + a.batch]
            parts.append(run_condition(op, cop, envs[:len(ss)], ss, tr, bi, la, ga, a.mode,
                                       max_steps=a.max_steps, cond_id=i + 1))
        df = pd.concat(parts); frames.append(df)
        pd.concat(frames).to_csv(out, index=False)
        print(f"[{i+1}/{len(grid)}] {a.mode} tremor={tr*100:g}cm bias={bi*100:g}cm latency={la} knob={ga:g} "
              f"gamma_eff={df.gamma_eff.mean():.3f} success={df.success.mean():.2f} "
              f"dev_intent={df.fidelity_intent_cm.mean():.2f}cm ({time.time()-t0:.0f}s)", flush=True)
    print("wrote", out)


if __name__ == "__main__":
    main()
