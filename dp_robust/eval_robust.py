"""
Robustness evaluation of Diffusion Policy (Push-T, low-dim keypoints) under
observation noise and action perturbation, with a configurable action horizon.

All episodes of one condition run in lock-step and share a single batched
policy call per replanning step, so a full sweep is feasible on CPU.

Perturbation model (units are Push-T pixels; the workspace is 512 x 512):
  * Observation noise: i.i.d. Gaussian N(0, obs_sigma^2) added to the 20-D
    observation the POLICY sees (9 block keypoints + agent position). The
    simulator state is untouched.
  * Action perturbation: i.i.d. Gaussian N(0, act_sigma^2) added to every
    executed action (the PD-controller target position), clipped to [0, 512].
  * Action horizon H: number of predicted actions executed before replanning
    (1 <= H <= horizon - n_obs_steps + 1; 15 for the default config).

Noise is drawn from an RNG seeded by (episode seed, condition), so different
conditions see reproducible noise and identical initial states.
"""
import argparse
import itertools
import pathlib
import sys
import time

import dill
import hydra
import matplotlib
import matplotlib.cm
if not hasattr(matplotlib.cm, "get_cmap"):   # removed in matplotlib 3.9; used by the Push-T keypoint manager
    matplotlib.cm.get_cmap = lambda name=None, lut=None: matplotlib.colormaps[name] if lut is None \
        else matplotlib.colormaps[name].resampled(lut)
import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

from diffusion_policy.env.pusht.pusht_keypoints_env import PushTKeypointsEnv
from diffusion_policy.model.common.normalizer import LinearNormalizer

OmegaConf.register_new_resolver("eval", eval, replace=True)

WORKSPACE = 512.0


# --------------------------------------------------------------------------- policy
def load_policy(ckpt_path, device="cpu", inference_steps=None):
    """Load either an original training checkpoint (dill-pickled) or a portable one
    written by export_portable.py ({"cfg_yaml": str, "state_dict": tensors})."""
    try:
        payload = torch.load(ckpt_path, map_location=device, weights_only=True)
    except Exception:
        try:                                   # torch >= 1.13
            payload = torch.load(ckpt_path, map_location=device, pickle_module=dill, weights_only=False)
        except TypeError:                      # older torch has no weights_only
            payload = torch.load(open(ckpt_path, "rb"), pickle_module=dill, map_location=device)
    if "cfg_yaml" in payload:
        cfg = OmegaConf.create(payload["cfg_yaml"])
        state_dict = payload["state_dict"]
    else:
        cfg = payload["cfg"]
        key = "ema_model" if cfg.training.get("use_ema", False) else "model"
        if key not in payload["state_dicts"]:
            key = next(iter(payload["state_dicts"]))
        state_dict = payload["state_dicts"][key]
    policy = hydra.utils.instantiate(cfg.policy)
    policy.load_state_dict(state_dict)
    policy.to(device).eval()
    if inference_steps is not None:
        policy.num_inference_steps = inference_steps
    return policy, cfg


def build_untrained_policy(device="cpu", inference_steps=10):
    """Random-weight policy with the paper's Push-T low-dim config (pipeline smoke test only)."""
    repo = pathlib.Path(__file__).resolve().parents[1]
    with hydra.initialize_config_dir(str(repo / "diffusion_policy" / "config"), version_base=None):
        cfg = hydra.compose("train_diffusion_unet_lowdim_workspace", overrides=["task=pusht_lowdim"])
    policy = hydra.utils.instantiate(cfg.policy)
    normalizer = LinearNormalizer()
    normalizer.fit({"obs": torch.rand(512, cfg.task.obs_dim) * WORKSPACE,
                    "action": torch.rand(512, cfg.task.action_dim) * WORKSPACE})
    policy.set_normalizer(normalizer)
    policy.to(device).eval()
    policy.num_inference_steps = inference_steps
    return policy, cfg


# --------------------------------------------------------------------------- rollout
def run_condition(policy, cfg, seeds, obs_sigma=0.0, act_sigma=0.0, horizon_exec=8,
                  max_steps=300, legacy=True, cond_id=0):
    """Roll out len(seeds) episodes in lock-step. Returns per-episode metrics."""
    To = cfg.n_obs_steps
    max_h = cfg.horizon - To + 1
    assert 1 <= horizon_exec <= max_h, f"action horizon must be in [1, {max_h}]"
    policy.n_action_steps = horizon_exec

    kp_kwargs = PushTKeypointsEnv.genenerate_keypoint_manager_params()
    envs = [PushTKeypointsEnv(legacy=legacy, keypoint_visible_rate=1.0,
                              agent_keypoints=False, **kp_kwargs) for _ in seeds]
    rngs = [np.random.default_rng([int(s), int(cond_id)]) for s in seeds]
    obs_hist, max_reward, success_step = [], np.zeros(len(seeds)), np.full(len(seeds), -1)
    action_jerk = [[] for _ in seeds]
    last_action = [None] * len(seeds)

    for i, (env, s) in enumerate(zip(envs, seeds)):
        env.seed(int(s))
        o = env.reset()
        obs_hist.append([o] * To)           # pad history with the first frame

    done = np.zeros(len(seeds), dtype=bool)
    step = 0
    while step < max_steps and not done.all():
        Do = obs_hist[0][-1].shape[-1] // 2
        clean = np.stack([np.stack(h[-To:]) for h in obs_hist])          # (B, To, 2*Do)
        noisy = clean[..., :Do].astype(np.float32).copy()
        if obs_sigma > 0:
            for b in range(len(seeds)):
                noisy[b] += rngs[b].normal(0.0, obs_sigma, size=noisy[b].shape).astype(np.float32)
        obs_dict = {"obs": torch.from_numpy(noisy),
                    "obs_mask": torch.from_numpy(clean[..., Do:] > 0.5)}
        with torch.no_grad():
            actions = policy.predict_action(obs_dict)["action"].cpu().numpy()  # (B, H, 2)

        for k in range(horizon_exec):
            if step >= max_steps:
                break
            for b, env in enumerate(envs):
                if done[b]:
                    continue
                a = actions[b, k].copy()
                if act_sigma > 0:
                    a += rngs[b].normal(0.0, act_sigma, size=a.shape)
                a = np.clip(a, 0.0, WORKSPACE)
                if last_action[b] is not None:
                    action_jerk[b].append(float(np.linalg.norm(a - last_action[b])))
                last_action[b] = a
                o, r, d, info = env.step(a)
                obs_hist[b].append(o)
                if r > max_reward[b]:
                    max_reward[b] = r
                if r >= 0.95 and success_step[b] < 0:   # env's own success threshold
                    success_step[b] = step
                done[b] = d
            step += 1

    return pd.DataFrame({
        "seed": seeds,
        "obs_sigma": obs_sigma,
        "act_sigma": act_sigma,
        "action_horizon": horizon_exec,
        "max_reward": max_reward,                       # Push-T score = max coverage over episode
        "success": success_step >= 0,
        "steps_to_success": np.where(success_step >= 0, success_step, np.nan),
        "mean_action_change": [np.mean(j) if j else np.nan for j in action_jerk],
    })


# --------------------------------------------------------------------------- CLI
def parse_list(s, cast=float):
    return [cast(x) for x in s.split(",") if x != ""]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", help="pretrained checkpoint (.ckpt); omit with --smoke-test")
    ap.add_argument("--smoke-test", action="store_true", help="use a random-weight policy to test the pipeline")
    ap.add_argument("--obs-sigma", default="0", help="comma list, pixels")
    ap.add_argument("--act-sigma", default="0", help="comma list, pixels")
    ap.add_argument("--horizon", default="8", help="comma list of action horizons")
    ap.add_argument("--n-seeds", type=int, default=50)
    ap.add_argument("--start-seed", type=int, default=100000, help="paper's test seeds start at 100000")
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--inference-steps", type=int, default=None, help="override DDPM denoising steps")
    ap.add_argument("--out", default="results/sweep.csv")
    ap.add_argument("--threads", type=int, default=None)
    args = ap.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    if args.smoke_test:
        policy, cfg = build_untrained_policy(inference_steps=args.inference_steps or 10)
    else:
        if not args.ckpt:
            sys.exit("--ckpt is required unless --smoke-test")
        policy, cfg = load_policy(args.ckpt, inference_steps=args.inference_steps)

    seeds = list(range(args.start_seed, args.start_seed + args.n_seeds))
    grid = list(itertools.product(parse_list(args.obs_sigma), parse_list(args.act_sigma),
                                  parse_list(args.horizon, int)))
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    frames = []
    for i, (os_, as_, h) in enumerate(grid):
        t0 = time.time()
        df = run_condition(policy, cfg, seeds, os_, as_, h, args.max_steps, cond_id=i + 1)
        frames.append(df)
        pd.concat(frames).to_csv(out, index=False)     # checkpoint after every condition
        print(f"[{i+1}/{len(grid)}] obs_sigma={os_:g} act_sigma={as_:g} H={h:2d} "
              f"score={df.max_reward.mean():.3f}±{df.max_reward.std(ddof=1)/np.sqrt(len(df)):.3f} "
              f"success={df.success.mean():.2f}  ({time.time()-t0:.0f}s)", flush=True)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
