"""
Diffusion-based shared autonomy on Push-T (low-dim keypoints).

  operator (pilot):  an independently trained policy (Transformer Diffusion Policy)
                     standing in for a skilled human, corrupted by a human-error model:
                       - tremor : i.i.d. Gaussian jitter on every commanded action (px)
                       - bias   : constant offset of fixed magnitude, random direction per episode (px)
                       - latency: the operator plans from observations delayed by d env steps
  copilot:           a second Diffusion Policy (CNN U-Net). Following Yoneda et al. (RSS 2023),
                     the operator's commanded action chunk is forward-diffused to step
                     k = gamma * T_train and then denoised by the copilot, conditioned on the
                     robot's CURRENT (undelayed) observation.
                       gamma = 0  -> pure teleoperation (operator passes through)
                       gamma = 1  -> full autonomy (copilot ignores operator)

Metrics per episode: Push-T score (max coverage), success (coverage >= 0.95),
fidelity_cmd (mean ||executed - operator command||, px), and
fidelity_intent (mean ||executed - operator's error-free intent||, px).
"""
import argparse
import os
os.environ.setdefault("USE_FLAX", "NO")   # diffusers 0.11 breaks with recent jax
import itertools
import pathlib
import sys
import time

import hydra
import numpy as np
import pandas as pd
import torch

from diffusion_policy.env.pusht.pusht_keypoints_env import PushTKeypointsEnv
from diffusion_policy.model.common.normalizer import LinearNormalizer

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from eval_robust import load_policy, WORKSPACE  # noqa: E402


# --------------------------------------------------------------------------- models
def build_untrained(config_name, inference_steps=10):
    repo = pathlib.Path(__file__).resolve().parents[1]
    with hydra.initialize_config_dir(str(repo / "diffusion_policy" / "config"), version_base=None):
        cfg = hydra.compose(config_name, overrides=["task=pusht_lowdim"])
    policy = hydra.utils.instantiate(cfg.policy)
    norm = LinearNormalizer()
    norm.fit({"obs": torch.rand(512, cfg.task.obs_dim) * WORKSPACE,
              "action": torch.rand(512, cfg.task.action_dim) * WORKSPACE})
    policy.set_normalizer(norm)
    policy.eval()
    policy.num_inference_steps = inference_steps
    return policy, cfg


def _copilot_setup(policy, nobs, T, Da, dev):
    """Conditioning for the three Diffusion Policy variants. Returns (cond_data, cond_mask, call, sample_own):
    call(traj, t) evaluates the denoiser; sample_own() draws the copilot's own full plan, as the full
    trajectory the denoiser works on (actions, plus observations for the inpainting variant)."""
    B, To, Do = nobs.shape[0], policy.n_obs_steps, nobs.shape[-1]
    if getattr(policy, "obs_as_cond", False):                       # Transformer: obs tokens as condition
        cond = nobs[:, :To]
        cd = torch.zeros(B, T, Da, device=dev); cm = torch.zeros_like(cd, dtype=torch.bool)
        return None, None, (lambda tr, t: policy.model(tr, t, cond)), \
            (lambda: policy.conditional_sample(cd, cm, cond=cond))
    if getattr(policy, "obs_as_global_cond", False):                # CNN with global conditioning
        gc = nobs[:, :To].reshape(B, -1)
        cd = torch.zeros(B, T, Da, device=dev); cm = torch.zeros_like(cd, dtype=torch.bool)
        return None, None, (lambda tr, t: policy.model(tr, t, local_cond=None, global_cond=gc)), \
            (lambda: policy.conditional_sample(cd, cm, local_cond=None, global_cond=gc))
    cond_data = torch.zeros(B, T, Da + Do, device=dev)              # CNN inpainting: traj = [action, obs]
    cond_data[:, :To, Da:] = nobs[:, :To]
    cond_mask = torch.zeros_like(cond_data, dtype=torch.bool)
    cond_mask[:, :To, Da:] = True
    return cond_data, cond_mask, (lambda tr, t: policy.model(tr, t, local_cond=None, global_cond=None)), \
        (lambda: policy.conditional_sample(cond_data, cond_mask, local_cond=None, global_cond=None))


def _x0(nact, nobs, own, To, cond_mask, future_obs):
    """Clean trajectory to diffuse: the command, plus future-obs channels for the inpainting variant."""
    if cond_mask is None:
        return nact
    T = nact.shape[1]
    if future_obs == "self" and own is not None:
        obs_part = own[..., nact.shape[-1]:].clone()
    else:
        obs_part = nobs[:, To - 1:To].repeat(1, T, 1).clone()
    obs_part[:, :To] = nobs[:, :To]
    return torch.cat([nact, obs_part], dim=-1)


@torch.no_grad()
def copilot_denoise(policy, obs, cmd_chunk, gamma, generator=None, future_obs="hold"):
    """Partial diffusion: noise the operator chunk to level gamma, then denoise with the copilot.

    obs:        (B, To, Do) raw observation (copilot's view)
    cmd_chunk:  (B, T, Da)  raw operator action chunk, same index convention as action_pred
    future_obs: clean value of the inpainting model's FUTURE obs channels:
                'hold' = repeat the latest observation;
                'self' = the copilot's own prediction from a full sample at this state
                         (keeps the [action, obs] trajectory on the copilot's manifold)
    returns     (B, T, Da)  raw action chunk
    """
    if gamma <= 0:
        return cmd_chunk
    dev = next(policy.parameters()).device
    obs, cmd_chunk = obs.to(dev), cmd_chunk.to(dev)
    sched = policy.noise_scheduler
    T_train = sched.config.num_train_timesteps
    nobs = policy.normalizer["obs"].normalize(obs)
    B, To, Do = nobs.shape[0], policy.n_obs_steps, nobs.shape[-1]
    Da = cmd_chunk.shape[-1]
    nact = policy.normalizer["action"].normalize(cmd_chunk)

    T = nact.shape[1]
    cond_data, cond_mask, call, sample_own = _copilot_setup(policy, nobs, T, Da, dev)
    own = sample_own() if (cond_mask is not None and future_obs == "self" and gamma < 1) else None
    x0 = _x0(nact, nobs, own, To, cond_mask, future_obs)

    sched.set_timesteps(policy.num_inference_steps)
    timesteps = sched.timesteps
    if gamma >= 1:
        traj = torch.randn(x0.shape, generator=generator).to(dev)
        steps = timesteps
    else:
        k = int(round(gamma * (T_train - 1)))
        steps = timesteps[timesteps <= k]
        if len(steps) == 0:
            return cmd_chunk.cpu()
        noise = torch.randn(x0.shape, generator=generator).to(dev)
        traj = sched.add_noise(x0, noise, steps[:1].repeat(B))
    for t in steps:
        if cond_mask is not None:
            traj[cond_mask] = cond_data[cond_mask]
        out = call(traj, t.to(dev))
        traj = _ddpm_step(sched, out, t, traj, generator)
    if cond_mask is not None:
        traj[cond_mask] = cond_data[cond_mask]
    return policy.normalizer["action"].unnormalize(traj[..., :Da]).cpu()


def _ddpm_step(sched, out, t, traj, generator):
    """One DDPM step (epsilon prediction, fixed_small variance, clipped x0, one train step per inference
    step) computed on traj's device, with the variance noise drawn on CPU from `generator` so results are
    reproducible on any device. Equivalent to diffusers' DDPMScheduler.step for this configuration."""
    cfg = sched.config
    if not (cfg.prediction_type == "epsilon" and cfg.variance_type == "fixed_small"
            and sched.num_inference_steps == cfg.num_train_timesteps):
        sched.alphas_cumprod = sched.alphas_cumprod.cpu()
        res = sched.step(out.cpu(), t, traj.cpu(), generator=generator).prev_sample
        return res.to(traj.device)
    ti = int(t)
    abar = sched.alphas_cumprod
    a_t = float(abar[ti]); a_prev = float(abar[ti - 1]) if ti > 0 else 1.0
    beta_prod_t, beta_prod_prev = 1 - a_t, 1 - a_prev
    alpha_cur = a_t / a_prev; beta_cur = 1 - alpha_cur
    x0 = (traj - beta_prod_t ** 0.5 * out) / a_t ** 0.5
    if cfg.clip_sample:
        x0 = x0.clamp(-1, 1)
    mean = (a_prev ** 0.5 * beta_cur / beta_prod_t) * x0 + (alpha_cur ** 0.5 * beta_prod_prev / beta_prod_t) * traj
    if ti > 0:
        var = max(beta_prod_prev / beta_prod_t * beta_cur, 1e-20)
        noise = torch.randn(out.shape, dtype=out.dtype, generator=generator).to(traj.device)
        mean = mean + var ** 0.5 * noise
    return mean


@torch.no_grad()
def copilot_select(policy, obs, cmd_chunk, gamma, K, start, H, state, generator=None, future_obs="self",
                   debias=False, gain=0.2, dims=None):
    """Intent-anchored partial diffusion (best of K).

    The operator chunk is partially diffused K times with independent noise; among the K denoised candidates
    the one closest to the operator's command over the executed window [start, start+H) is kept. A larger
    gamma can then repair the command while the selection keeps the candidate in the operator's mode
    (e.g. which object it is heading for) instead of a mode the copilot happens to prefer.

    debias: before diffusion, subtract a bias estimate b that integrates the mean residual between the
            (debiased) command and the selected candidate, b <- b + gain * mean(cmd - b - selected). Partial
            diffusion keeps most of a bias, so the integrator accumulates what survives until it is removed.
    returns (actions (B,T,Da) raw, state)
    """
    B, T, Da = cmd_chunk.shape
    dsel = list(range(Da)) if dims is None else list(dims)
    cmd = cmd_chunk.clone()
    if debias:
        b = state.get("b")
        if b is None:
            b = np.zeros((B, len(dsel)), dtype=np.float32)
        cmd[..., dsel] = cmd[..., dsel] - torch.as_tensor(b)[:, None, :]
    obs_k = obs.repeat_interleave(K, 0)
    cmd_k = cmd.repeat_interleave(K, 0)
    cand = copilot_denoise(policy, obs_k, cmd_k, gamma, generator, future_obs).reshape(B, K, T, Da)
    w = slice(start, start + H)
    d = ((cand[:, :, w, :] - cmd[:, None, w, :]) ** 2).sum(-1).mean(-1)          # (B,K)
    best = d.argmin(1)
    out = cand[torch.arange(B), best]
    if debias:
        m = (cmd[:, w][..., dsel] - out[:, w][..., dsel]).mean(1).numpy()
        state["b"] = b + gain * m
    state["spread"] = d.std(1).numpy()
    return out, state


VARIANTS = {   # ablations of the adaptive copilot: (subtract bias, adaptive denoise, lag alignment)
    "full": (True, True, False), "nobias": (False, True, False), "biasonly": (True, False, False),
    "lag": (True, True, True),
}


@torch.no_grad()
def copilot_adaptive(policy, obs, cmd_chunk, c, state, start, H, generator=None, lam=0.8, dims=None,
                     variant="full", max_lag=7, lag_gain=0.8):
    """Error-decomposed adaptive assistance (our variant).

    The copilot first draws its own plan (full sample). The residual between the operator's command and that
    plan over the chunk about to be executed is split into
      * a persistent part: its chunk mean, smoothed across replans with an EMA (weight lam on the past).
        A constant operator bias survives the averaging, whereas disagreements in strategy change direction
        from replan to replan and largely cancel. This estimate is subtracted from the command.
      * a high-frequency part: the within-chunk RMS around that mean, i.e. tremor-like jitter.
        The command is noised to the smallest diffusion step whose noise std reaches c times this RMS,
        and denoised by the copilot with its own predicted future observations.
    state: dict with 'b' (B,Da) and 'n' (B,) carried across replans of an episode.
    dims:  action dimensions the operator's error can affect (default: all), e.g. the translational
           channels of an end-effector pose command; only these enter the residual statistics.
    variant: 'full' | 'nobias' (no bias subtraction) | 'biasonly' (no denoising, k = 0) |
           'lag' (full + latency alignment: the command chunk is shifted forward by the lag s that best
           aligns its shape with the copilot's plan; the shape-mismatch cost per candidate lag is smoothed
           with the same EMA, and a shift is applied only if it lowers the cost below lag_gain x the zero-lag
           cost, so that strategy disagreements do not trigger spurious shifts).
    Returns (actions raw (B,T,Da), gamma_eff (B,), state).
    """
    dev = next(policy.parameters()).device
    obs, cmd_chunk = obs.to(dev), cmd_chunk.to(dev)
    sched = policy.noise_scheduler
    nobs = policy.normalizer["obs"].normalize(obs)
    B, To, Do = nobs.shape[0], policy.n_obs_steps, nobs.shape[-1]
    T, Da = cmd_chunk.shape[1], cmd_chunk.shape[-1]
    nact = policy.normalizer["action"].normalize(cmd_chunk)
    cond_data, cond_mask, call, sample_own = _copilot_setup(policy, nobs, T, Da, dev)
    own = sample_own()
    dsel = list(range(Da)) if dims is None else list(dims)
    use_bias, use_denoise, use_lag = VARIANTS[variant]
    lag_hat = np.zeros(B, dtype=int)
    if use_lag:
        S = min(max_lag, T - start - H)
        o_ = own[:, start:start + H, dsel]
        cost = []
        for s_ in range(S + 1):
            r_ = nact[:, start + s_:start + s_ + H, dsel] - o_
            r_ = r_ - r_.mean(dim=1, keepdim=True)
            cost.append((r_ ** 2).mean(dim=(1, 2)).cpu().numpy())
        cost = np.stack(cost, 1)                                                        # (B,S+1)
        state["lc"] = cost if state.get("lc") is None else lam * state["lc"] + (1 - lam) * cost
        best = state["lc"].argmin(1)
        ok = state["lc"][np.arange(B), best] < lag_gain * state["lc"][:, 0]
        lag_hat = np.where(ok, best, 0)
        idx = torch.as_tensor(np.minimum(np.arange(T)[None] + lag_hat[:, None], T - 1), device=dev)
        nact = torch.gather(nact, 1, idx[..., None].expand(-1, -1, Da))
    state["lag"] = lag_hat
    res = (nact[:, start:start + H, dsel] - own[:, start:start + H, dsel]).cpu().numpy()   # (B,H,|d|)
    m = res.mean(axis=1)                                                               # (B,Da)
    hf = np.sqrt(((res - m[:, None]) ** 2).mean(axis=(1, 2)))                          # (B,)
    if state.get("b") is None:
        state["b"] = np.zeros_like(m); state["n"] = np.zeros(B)
    state["n"] = state["n"] + 1
    # EMA with bias correction for the first replans
    state["b"] = lam * state["b"] + (1 - lam) * m
    b_hat = state["b"] / (1 - lam ** state["n"])[:, None]
    nact_c = nact.clone()
    if use_bias:
        nact_c[..., dsel] = nact[..., dsel] - torch.as_tensor(b_hat, dtype=nact.dtype, device=dev)[:, None, :]
    abar = sched.alphas_cumprod.cpu().numpy()
    sig = np.sqrt(1.0 - abar)                                   # increasing in k
    k_b = np.searchsorted(sig, c * hf).clip(0, len(sig) - 1)
    if not use_denoise:
        k_b = np.zeros_like(k_b)
        out_a = policy.normalizer["action"].unnormalize(nact_c[..., :Da]).cpu()
        return out_a, k_b / (len(sig) - 1), state
    x0 = _x0(nact_c, nobs, own, To, cond_mask, "self")
    noise = torch.randn(x0.shape, generator=generator).to(dev)
    kt = torch.as_tensor(k_b, dtype=torch.long)
    sched.alphas_cumprod = sched.alphas_cumprod.to(dev)
    traj = sched.add_noise(x0, noise, kt.to(dev))
    sched.alphas_cumprod = sched.alphas_cumprod.cpu()
    sched.set_timesteps(policy.num_inference_steps)
    active_from = torch.as_tensor(k_b, device=dev)
    for t in sched.timesteps[sched.timesteps <= int(k_b.max())]:
        if cond_mask is not None:
            traj[cond_mask] = cond_data[cond_mask]
        out = call(traj, t.to(dev))
        new = _ddpm_step(sched, out, t, traj, generator)
        act = (active_from >= int(t)).view(B, 1, 1)
        traj = torch.where(act, new, traj)
    if cond_mask is not None:
        traj[cond_mask] = cond_data[cond_mask]
    out_a = policy.normalizer["action"].unnormalize(traj[..., :Da]).cpu()
    return out_a, k_b / (len(sig) - 1), state


# --------------------------------------------------------------------------- rollout
def run_condition(operator, copilot, seeds, tremor=0.0, bias=0.0, latency=0, gamma=0.0,
                  horizon_exec=8, max_steps=300, cond_id=0, legacy=True, future_obs="hold",
                  mode="diffusion", variant="full", lam=0.8, k_samples=8, drift_period=0):
    """mode: 'diffusion' (partial diffusion at level gamma), 'lowpass' (EMA filter on commands,
    gamma = weight of the newest command), 'blend' (linear arbitration: (1-gamma)*command +
    gamma*copilot's own plan), 'adaptive' (residual-matched noise level, gamma = factor c)."""
    To = copilot.n_obs_steps
    start = To - 1
    dev = next(copilot.parameters()).device
    operator.n_action_steps = horizon_exec
    kp = PushTKeypointsEnv.genenerate_keypoint_manager_params()
    envs = [PushTKeypointsEnv(legacy=legacy, keypoint_visible_rate=1.0, agent_keypoints=False, **kp)
            for _ in seeds]
    rngs = [np.random.default_rng([int(s), int(cond_id)]) for s in seeds]
    gen = torch.Generator().manual_seed(int(cond_id) * 7919 + int(seeds[0]))
    torch.manual_seed(int(cond_id) * 104729 + int(seeds[0]))   # operator's own sampling noise (global RNG)
    bias_vec, bias_th = [], []
    for r in rngs:
        th = r.uniform(0, 2 * np.pi)
        bias_th.append(th)
        bias_vec.append(bias * np.array([np.cos(th), np.sin(th)]))
    hist = []
    for env, s in zip(envs, seeds):
        env.seed(int(s))
        o = env.reset()
        hist.append([o] * (To + latency))
    B = len(seeds)
    max_reward = np.zeros(B)
    success = np.zeros(B, dtype=bool)
    dev_cmd = [[] for _ in seeds]
    dev_int = [[] for _ in seeds]
    geff = [[] for _ in seeds]
    lags = [[] for _ in seeds]
    ad_state = {}
    lp_state = [None] * B
    done = np.zeros(B, dtype=bool)
    step = 0

    def obs_batch(delay):
        arr = np.stack([np.stack(h[len(h) - To - delay: len(h) - delay]) for h in hist])
        Do = arr.shape[-1] // 2
        return torch.from_numpy(arr[..., :Do].astype(np.float32)), torch.from_numpy(arr[..., Do:] > 0.5)

    while step < max_steps and not done.all():
        op_obs, op_mask = obs_batch(latency)               # operator sees delayed state
        cur_obs, cur_mask = obs_batch(0)                   # copilot sees current state
        with torch.no_grad():
            intent = operator.predict_action({"obs": op_obs.to(dev), "obs_mask": op_mask.to(dev)})["action_pred"]
        intent_np = intent.cpu().numpy()
        # align operator chunk to the copilot's horizon (both use index To-1 = current step);
        # pad beyond the operator's prediction horizon by holding its last action
        Tc = copilot.horizon
        if intent_np.shape[1] < Tc:
            pad = np.repeat(intent_np[:, -1:], Tc - intent_np.shape[1], axis=1)
            intent_np = np.concatenate([intent_np, pad], axis=1)
        intent_np = intent_np[:, :Tc]
        assert operator.n_obs_steps == To, "operator and copilot must share n_obs_steps"
        cmd_np = intent_np.copy()
        for b in range(B):
            if drift_period > 0:      # drifting bias: its direction turns once per drift_period control steps
                th = bias_th[b] + 2 * np.pi * step / drift_period
                bias_vec[b] = bias * np.array([np.cos(th), np.sin(th)])
            cmd_np[b] += bias_vec[b]
            if tremor > 0:
                cmd_np[b] += rngs[b].normal(0, tremor, size=cmd_np[b].shape)
        cmd_np = np.clip(cmd_np, 0, WORKSPACE).astype(np.float32)
        g_now = np.full(B, np.nan)
        if mode == "diffusion":
            exec_chunk = copilot_denoise(copilot, cur_obs, torch.from_numpy(cmd_np), gamma, gen, future_obs).numpy()
            g_now[:] = gamma
        elif mode == "blend":
            own = copilot_denoise(copilot, cur_obs, torch.from_numpy(cmd_np), 1.0, gen).numpy()
            exec_chunk = (1 - gamma) * cmd_np + gamma * own
        elif mode == "lowpass":
            exec_chunk = cmd_np
        elif mode in ("select", "select_debias"):
            a_t, ad_state = copilot_select(copilot, cur_obs, torch.from_numpy(cmd_np), gamma, k_samples, start,
                                           horizon_exec, ad_state, gen, future_obs, debias=(mode == "select_debias"))
            exec_chunk = a_t.numpy(); g_now[:] = gamma
        elif mode == "adaptive":
            a_t, g_now, ad_state = copilot_adaptive(copilot, cur_obs, torch.from_numpy(cmd_np), gamma, ad_state,
                                                    start, horizon_exec, gen, lam=lam, variant=variant)
            exec_chunk = a_t.numpy()
            for b in range(B):
                lags[b].append(int(ad_state["lag"][b]))
        else:
            raise ValueError(mode)

        for k in range(horizon_exec):
            if step >= max_steps:
                break
            j = start + k
            for b, env in enumerate(envs):
                if done[b]:
                    continue
                a = np.clip(exec_chunk[b, j], 0, WORKSPACE)
                if mode == "lowpass":
                    a = a if lp_state[b] is None else gamma * a + (1 - gamma) * lp_state[b]
                    lp_state[b] = a
                if k == 0 and not np.isnan(g_now[b]):
                    geff[b].append(float(g_now[b]))
                dev_cmd[b].append(float(np.linalg.norm(a - cmd_np[b, j])))
                dev_int[b].append(float(np.linalg.norm(a - intent_np[b, j])))
                o, r, d, _ = env.step(a)
                hist[b].append(o)
                max_reward[b] = max(max_reward[b], r)
                success[b] |= r >= 0.95
                done[b] = d
            step += 1

    return pd.DataFrame({
        "seed": seeds, "mode": mode, "variant": variant if mode == "adaptive" else "", "lam": lam,
        "drift_period": drift_period,
        "lag_est": [np.mean(x) if x else np.nan for x in lags], "tremor": tremor, "bias": bias, "latency": latency, "gamma": gamma,
        "gamma_eff": [np.mean(x) if x else np.nan for x in geff],
        "action_horizon": horizon_exec, "future_obs": future_obs, "max_reward": max_reward, "success": success,
        "fidelity_cmd": [np.mean(x) for x in dev_cmd],
        "fidelity_intent": [np.mean(x) for x in dev_int],
    })


# --------------------------------------------------------------------------- CLI
def lst(s, cast=float):
    return [cast(x) for x in s.split(",") if x != ""]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--copilot-ckpt")
    ap.add_argument("--operator-ckpt")
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--tremor", default="0")
    ap.add_argument("--bias", default="0")
    ap.add_argument("--latency", default="0")
    ap.add_argument("--gamma", default="0,0.2,0.4,0.6,0.8,1")
    ap.add_argument("--horizon", type=int, default=8)
    ap.add_argument("--n-seeds", type=int, default=50)
    ap.add_argument("--start-seed", type=int, default=100000)
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--inference-steps", type=int, default=None)
    ap.add_argument("--out", default="results/shared_autonomy.csv")
    ap.add_argument("--future-obs", choices=["hold", "self"], default="hold")
    ap.add_argument("--mode", choices=["diffusion", "lowpass", "blend", "adaptive", "select", "select_debias"],
                    default="diffusion")
    ap.add_argument("--k-samples", type=int, default=8, help="candidates for the select modes")
    ap.add_argument("--drift-period", type=int, default=0,
                    help="if > 0, the bias direction rotates once per this many control steps (drifting bias)")
    ap.add_argument("--settings", default=None,
                    help="comma list of error settings instead of the tremor x bias x latency product, "
                         "e.g. n,t10,b40,l4 (n = no error)")
    ap.add_argument("--operator-label", default="transformer", help="written to the CSV")
    ap.add_argument("--variant", default="full", help="adaptive ablation: full | nobias | biasonly | lag")
    ap.add_argument("--lam", type=float, default=0.8, help="EMA weight of the adaptive copilot")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    if args.smoke_test:
        copilot, _ = build_untrained("train_diffusion_unet_lowdim_workspace", args.inference_steps or 10)
        operator, _ = build_untrained("train_diffusion_transformer_lowdim_pusht_workspace", args.inference_steps or 10)
    else:
        if not (args.copilot_ckpt and args.operator_ckpt):
            sys.exit("need --copilot-ckpt and --operator-ckpt (or --smoke-test)")
        copilot, _ = load_policy(args.copilot_ckpt, device=args.device, inference_steps=args.inference_steps)
        operator, _ = load_policy(args.operator_ckpt, device=args.device, inference_steps=args.inference_steps)
    if args.device.startswith("cuda"):
        torch.set_num_threads(1)      # several workers share few CPUs; avoid thread oversubscription
    print(f"device={args.device}", flush=True)

    seeds = list(range(args.start_seed, args.start_seed + args.n_seeds))
    if args.settings:
        def parse(tok):
            tok = tok.strip()
            if tok == "n":
                return (0.0, 0.0, 0)
            v = float(tok[1:])
            return {"t": (v, 0.0, 0), "b": (0.0, v, 0), "l": (0.0, 0.0, int(v))}[tok[0]]
        grid = [(*parse(tk), g) for tk in args.settings.split(",") for g in lst(args.gamma)]
    else:
        grid = list(itertools.product(lst(args.tremor), lst(args.bias), lst(args.latency, int), lst(args.gamma)))
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    frames = []
    for i, (tr, bi, la, ga) in enumerate(grid):
        t0 = time.time()
        df = run_condition(operator, copilot, seeds, tr, bi, la, ga, args.horizon, args.max_steps, cond_id=i + 1,
                           future_obs=args.future_obs, mode=args.mode, variant=args.variant, lam=args.lam,
                           k_samples=args.k_samples, drift_period=args.drift_period)
        df.insert(1, "operator", args.operator_label)
        frames.append(df)
        pd.concat(frames).to_csv(out, index=False)
        print(f"[{i+1}/{len(grid)}] {args.mode}/{args.variant}/lam{args.lam:g} lag={df.lag_est.mean():.2f} tremor={tr:g} bias={bi:g} latency={la} knob={ga:.2f} "
              f"gamma_eff={df.gamma_eff.mean():.3f} "
              f"score={df.max_reward.mean():.3f} success={df.success.mean():.2f} "
              f"dev_intent={df.fidelity_intent.mean():.1f}px ({time.time()-t0:.0f}s)", flush=True)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
