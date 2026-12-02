"""Diagnostic: how far does copilot_denoise move a clean operator chunk at small gamma?
Compares two choices for the clean value of the copilot's FUTURE observation channels
(inpainting variant): 'hold' (repeat latest obs, current implementation) vs 'self'
(the copilot's own predicted obs trajectory from a full sample at the same state)."""
import sys, pathlib
import numpy as np, torch
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from eval_robust import load_policy
from shared_autonomy import copilot_denoise
from diffusion_policy.env.pusht.pusht_keypoints_env import PushTKeypointsEnv

torch.manual_seed(0)
cp, _ = load_policy(sys.argv[1]); op, _ = load_policy(sys.argv[2])
kp = PushTKeypointsEnv.genenerate_keypoint_manager_params()
obs, mask = [], []
for s in range(100000, 100016):
    env = PushTKeypointsEnv(legacy=True, keypoint_visible_rate=1.0, agent_keypoints=False, **kp)
    env.seed(s); o = env.reset()
    r = np.random.default_rng(s)
    for _ in range(int(r.integers(0, 40))):   # random warm-up so states vary
        o, *_ = env.step(np.clip(o[18:20] + r.normal(0, 20, 2), 0, 512))
    h = np.stack([o, o]); Do = h.shape[-1] // 2
    obs.append(h[:, :Do]); mask.append(h[:, Do:] > .5)
obs = torch.tensor(np.stack(obs), dtype=torch.float32); mask = torch.tensor(np.stack(mask))
with torch.no_grad():
    intent = op.predict_action({"obs": obs, "obs_mask": mask})["action_pred"]
pad = intent[:, -1:].repeat(1, cp.horizon - intent.shape[1], 1)
cmd = torch.cat([intent, pad], 1)

# copilot's own full sample -> its predicted future obs (normalised)
import shared_autonomy as sa
own = {}
orig = sa.copilot_denoise


def denoise_self(policy, o, c, g, gen=None):
    """same as copilot_denoise but clean future obs = copilot's own full-sample prediction"""
    if g <= 0:
        return c
    with torch.no_grad():
        nobs = policy.normalizer["obs"].normalize(o)
        B, To = nobs.shape[0], policy.n_obs_steps
        T, Da = c.shape[1], c.shape[-1]
        cond_data = torch.zeros(B, T, Da + nobs.shape[-1]); cond_mask = torch.zeros_like(cond_data, dtype=torch.bool)
        cond_data[:, :To, Da:] = nobs[:, :To]; cond_mask[:, :To, Da:] = True
        full = policy.conditional_sample(cond_data, cond_mask, local_cond=None, global_cond=None)
        x0 = torch.cat([policy.normalizer["action"].normalize(c), full[..., Da:]], -1)
        sched = policy.noise_scheduler; sched.set_timesteps(policy.num_inference_steps)
        k = int(round(g * (sched.config.num_train_timesteps - 1)))
        steps = sched.timesteps[sched.timesteps <= k]
        traj = sched.add_noise(x0, torch.randn(x0.shape), steps[:1].repeat(B)) if g < 1 else torch.randn(x0.shape)
        if g >= 1: steps = sched.timesteps
        for t in steps:
            traj[cond_mask] = cond_data[cond_mask]
            traj = sched.step(policy.model(traj, t, local_cond=None, global_cond=None), t, traj).prev_sample
        return policy.normalizer["action"].unnormalize(traj[..., :Da])


j = slice(1, 9)   # executed part of the chunk
print("gamma   hold_dev_px   self_dev_px   (mean ||out - cmd|| over executed steps)")
for g in [0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 1.0]:
    a = orig(cp, obs, cmd, g)
    b = denoise_self(cp, obs, cmd, g)
    da = (a[:, j] - cmd[:, j]).norm(dim=-1).mean().item()
    db = (b[:, j] - cmd[:, j]).norm(dim=-1).mean().item()
    print(f"{g:5.2f}   {da:10.1f}   {db:10.1f}", flush=True)
