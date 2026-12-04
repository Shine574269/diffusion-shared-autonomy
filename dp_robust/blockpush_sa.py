"""Diffusion shared autonomy when the copilot does not know the goal: multimodal BlockPush.

Two blocks must end in two targets, in any of four ways (which block first, which target it takes).
operator: the scripted pushing oracle of the task, told ONE of the four orders per episode (its intent),
          optionally with tremor on its commanded end-effector displacement.
copilot:  the Transformer Diffusion Policy trained on this task (seed 0). It has learned all four orders
          from the demonstrations but is not told which one the operator wants.
Shared control follows shared_autonomy.py (partial diffusion at gamma, linear blending, adaptive copilot).

Metrics per episode
    success        both blocks in different targets within max_steps
    intent_success success AND the first block placed is the operator's first block, in the operator's
                   first target (i.e. the task was done the way the operator wanted)
    first_block_ok the first block the robot touched is the operator's first block
    dev_mm         mean |executed - intended displacement| per step (mm)

usage: python blockpush_sa.py --copilot-ckpt C --mode diffusion --settings n,t4 --gamma 0,0.2,1 --out F.csv
"""
import argparse, os, pathlib, sys, time, types, collections, logging
logging.disable(logging.INFO)
os.environ.setdefault("USE_FLAX", "NO")
import numpy as np, pandas as pd, torch

# ---- minimal stand-ins for the tf_agents pieces the scripted oracle imports (only types and a base class)
def _stub_tf_agents():
    if "tf_agents" in sys.modules:
        return
    m = {n: types.ModuleType(n) for n in ["tf_agents", "tf_agents.policies", "tf_agents.policies.py_policy",
                                        "tf_agents.trajectories", "tf_agents.trajectories.policy_step",
                                        "tf_agents.trajectories.time_step", "tf_agents.typing",
                                        "tf_agents.typing.types"]}
    class PyPolicy:
        def __init__(self, *a, **k): pass
    m["tf_agents.policies.py_policy"].PyPolicy = PyPolicy
    m["tf_agents.trajectories.policy_step"].PolicyStep = collections.namedtuple(
        "PolicyStep", ["action", "state", "info"], defaults=[(), ()])
    m["tf_agents.trajectories.time_step"].TimeStep = object
    m["tf_agents.policies"].py_policy = m["tf_agents.policies.py_policy"]
    m["tf_agents.trajectories"].policy_step = m["tf_agents.trajectories.policy_step"]
    m["tf_agents.trajectories"].time_step = m["tf_agents.trajectories.time_step"]
    m["tf_agents.typing"].types = m["tf_agents.typing.types"]
    sys.modules.update(m)


_stub_tf_agents()
import gym.envs.registration as _reg                                                        # noqa: E402
if not hasattr(_reg.registry, "env_specs"):        # gym >= 0.26 keeps the registry as a plain dict
    class _Registry(dict):
        @property
        def env_specs(self): return self
    _reg.registry = _Registry(_reg.registry)
from gym import spaces                                                                     # noqa: E402
from diffusion_policy.env.block_pushing.block_pushing_multimodal import BlockPushMultimodal  # noqa: E402
from diffusion_policy.env.block_pushing.oracles.multimodal_push_oracle import MultimodalOrientedPushOracle  # noqa
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from eval_robust import load_policy                                  # noqa: E402
from shared_autonomy import copilot_denoise, copilot_adaptive, copilot_select  # noqa: E402

ORDERS = [(("block", "target"), ("block2", "target2")), (("block", "target2"), ("block2", "target")),
          (("block2", "target"), ("block", "target2")), (("block2", "target2"), ("block", "target"))]
BID = {"block": 0, "block2": 1}
TID = {"target": 0, "target2": 1}


class _TS:
    def __init__(self, obs, first): self.observation, self._first = obs, first
    def is_first(self): return self._first


class Episode:
    def __init__(self, seed, order):
        self.env = BlockPushMultimodal(control_frequency=10, shared_memory=False, seed=seed, abs_action=False)
        self.env.seed(seed)
        self.state = self.env.reset()
        self.env.time_step_spec = self.env.action_spec = lambda: None     # only used by tf_agents' base class
        self.oracle = MultimodalOrientedPushOracle(self.env)
        self.oracle._choose_goal_order = lambda: ORDERS[order]
        self.order = order
        self.first = True
        self.success = False

    def obs(self):
        return spaces.flatten(self.env.observation_space, self.state).astype(np.float32)

    def expert_actions(self):
        """What the scripted pusher would command now for each of the four orders (goal-conditioned expert)."""
        if not hasattr(self, "experts"):
            self.experts = []
            for j in range(4):
                o = MultimodalOrientedPushOracle(self.env)
                o._choose_goal_order = (lambda jj=j: ORDERS[jj])
                self.experts.append(o)
            self.expert_first = True
        acts = np.stack([np.asarray(o._action(_TS(self.state, self.expert_first), None).action, dtype=np.float64)
                         for o in self.experts])
        self.expert_first = False
        return acts

    def intent(self):
        a = self.oracle._action(_TS(self.state, self.first), None).action
        self.first = False
        return np.asarray(a, dtype=np.float64)

    def step(self, a):
        self.state, r, done, info = self.env.step(np.asarray(a, dtype=np.float32))
        if r >= 0.5:
            self.success = True
        return done

    def outcome(self):
        ev = self.env._event_manager.get_info()
        (b1, t1), _ = ORDERS[self.order]
        placed = [(s, k) for k, s in ev.items() if k.startswith("TARGET") and s >= 0]
        first_place = min(placed)[1] if placed else None
        reach = [(s, k) for k, s in ev.items() if k.startswith("REACH") and s >= 0]
        first_reach = min(reach)[1] if reach else None
        want_place = f"TARGET_{BID[b1]}_{TID[t1]}"
        return {"success": self.success,
                "intent_success": bool(self.success and first_place == want_place),
                "first_block_ok": first_reach == f"REACH_{BID[b1]}"}


def run_condition(copilot, seeds, tremor=0.0, gamma=0.0, mode="diffusion", max_steps=350, cond_id=0,
                  lam=0.97, variant="full", k_samples=8, goal_sigma=0.01, goal_decay=0.95, goal_tau=0.6):
    To, T = copilot.n_obs_steps, copilot.horizon
    start = To - 1
    B = len(seeds)
    rng = [np.random.default_rng([int(s), int(cond_id)]) for s in seeds]
    orders = [int(np.random.default_rng(int(s)).integers(4)) for s in seeds]    # same intent in every condition
    eps = [Episode(int(s), o) for s, o in zip(seeds, orders)]
    gen = torch.Generator().manual_seed(int(cond_id) * 7919 + int(seeds[0]))
    torch.manual_seed(int(cond_id) * 104729 + int(seeds[0]))
    hist = [[e.obs()] * To for e in eps]
    cmd_hist = [[np.zeros(2)] * To for _ in eps]
    done = np.zeros(B, bool)
    dev = [[] for _ in eps]; geff = [[] for _ in eps]
    st = {}
    plan_ms = []
    logits = np.zeros((B, 4)); goal_ok = [[] for _ in eps]; assist = [[] for _ in eps]
    for step in range(max_steps):
        if done.all():
            break
        intent = np.stack([e.intent() if not d else np.zeros(2) for e, d in zip(eps, done)])
        cmd_now = intent + np.stack([r.normal(0, tremor, 2) if tremor > 0 else np.zeros(2) for r in rng])
        for b in range(B):
            cmd_hist[b].append(cmd_now[b])
        chunk = np.stack([np.stack(ch[-(start + 1):] + [ch[-1]] * (T - start - 1)) for ch in cmd_hist]).astype(np.float32)
        obs = torch.from_numpy(np.stack([np.stack(h[-To:]) for h in hist]))
        t_plan = time.perf_counter()
        if mode in ("goalinf", "goalsel"):
            # Bayesian goal inference over the four orders with a goal-conditioned expert (privileged upper
            # bound): log-belief_g <- decay * log-belief_g - |cmd - expert_g|^2 / (2 sigma^2); act with the
            # expert of the most likely goal once its posterior exceeds gamma, else pass the command through.
            ex = chunk.copy(); g = np.full(B, gamma)
            for b, e in enumerate(eps):
                if done[b]:
                    continue
                A = e.expert_actions()
                logits[b] = goal_decay * logits[b] - ((A - cmd_now[b]) ** 2).sum(1) / (2 * goal_sigma ** 2)
                p_ = np.exp(logits[b] - logits[b].max()); p_ /= p_.sum()
                jb = int(p_.argmax())
                goal_ok[b].append(jb == orders[b])
                conf = p_[jb] > (gamma if mode == "goalinf" else goal_tau)
                if conf:
                    ex[b, start:] = A[jb]; assist[b].append(1.0)
                else:
                    assist[b].append(0.0)
            if mode == "goalsel":
                # the learned copilot executes: partial diffusion of the goal-anchored chunk (expert action of the
                # inferred goal when confident, otherwise the operator's command), keeping the nearest of K
                a_t, st = copilot_select(copilot, obs, torch.from_numpy(ex.astype(np.float32)), gamma, k_samples,
                                         start, T - start, st, gen)
                ex = a_t.numpy()
        elif mode == "operator" or gamma == 0 and mode == "diffusion":
            ex = chunk; g = np.zeros(B)
        elif mode == "diffusion":
            ex = copilot_denoise(copilot, obs, torch.from_numpy(chunk), gamma, gen).numpy(); g = np.full(B, gamma)
        elif mode == "blend":
            own = copilot_denoise(copilot, obs, torch.from_numpy(chunk), 1.0, gen).numpy()
            ex = (1 - gamma) * chunk + gamma * own; g = np.full(B, np.nan)
        elif mode in ("select", "select_debias"):
            a_t, st = copilot_select(copilot, obs, torch.from_numpy(chunk), gamma, k_samples, start, T - start,
                                     st, gen, debias=(mode == "select_debias"))
            ex = a_t.numpy(); g = np.full(B, gamma)
        elif mode == "adaptive":
            a_t, g, st = copilot_adaptive(copilot, obs, torch.from_numpy(chunk), gamma, st, start, T - start, gen,
                                          lam=lam, variant=variant)
            ex = a_t.numpy()
        else:
            raise ValueError(mode)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        plan_ms.append((time.perf_counter() - t_plan) * 1000 / B)
        for b, e in enumerate(eps):
            if done[b]:
                continue
            a = ex[b, start]
            dev[b].append(1000 * float(np.linalg.norm(a - intent[b])))
            if not np.isnan(g[b]):
                geff[b].append(float(g[b]))
            d = e.step(a)
            hist[b].append(e.obs())
            done[b] = d or e.success
    rows = []
    for b, (s, e) in enumerate(zip(seeds, eps)):
        rows.append({"seed": s, "order": orders[b], "mode": mode, "variant": variant if mode == "adaptive" else "",
                     "tremor_mm": tremor * 1000, "gamma": gamma, **e.outcome(),
                     "dev_mm": np.mean(dev[b]) if dev[b] else np.nan,
                     "gamma_eff": np.mean(geff[b]) if geff[b] else np.nan, "k_samples": k_samples,
                     "goal_correct": np.mean(goal_ok[b]) if goal_ok[b] else np.nan,
                     "assist_frac": np.mean(assist[b]) if assist[b] else np.nan,
                     "plan_ms_per_episode": float(np.mean(plan_ms)) if plan_ms else np.nan})
    for e in eps:
        e.env.close()
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--copilot-ckpt", required=True)
    ap.add_argument("--mode", default="diffusion", choices=["operator", "diffusion", "blend", "adaptive", "select", "select_debias", "goalinf", "goalsel"])
    ap.add_argument("--settings", default="n", help="n | t<mm> (tremor std per step on the displacement)")
    ap.add_argument("--gamma", default="0")
    ap.add_argument("--variant", default="full")
    ap.add_argument("--k-samples", type=int, default=8, help="candidates for the select modes")
    ap.add_argument("--lam", type=float, default=0.97, help="EMA weight per replan (replans every step here)")
    ap.add_argument("--n-seeds", type=int, default=50)
    ap.add_argument("--start-seed", type=int, default=200000)
    ap.add_argument("--stream", type=int, default=0, help="offsets the noise/sampler stream (cond_id) for repeat runs")
    ap.add_argument("--batch", type=int, default=25)
    ap.add_argument("--max-steps", type=int, default=350)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    if a.device.startswith("cuda"):
        torch.set_num_threads(1)
    cop, _ = load_policy(a.copilot_ckpt, device=a.device)
    grid = [((0.0 if t == "n" else float(t[1:]) / 1000), float(g)) for t in a.settings.split(",")
            for g in a.gamma.split(",")]
    seeds = list(range(a.start_seed, a.start_seed + a.n_seeds))
    out = pathlib.Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    frames = [pd.read_csv(out)] if out.exists() else []
    have = set()
    if frames:
        f0 = frames[0]
        for (tr, g), grp in f0.groupby(["tremor_mm", "gamma"]):
            if len(grp) >= a.n_seeds:
                have.add((round(tr, 6), round(g, 6)))
    for i, (tr, g) in enumerate(grid):
        if (round(tr * 1000, 6), round(g, 6)) in have:
            continue
        t0 = time.time(); parts = []
        for c0 in range(0, len(seeds), a.batch):
            parts.append(run_condition(cop, seeds[c0:c0 + a.batch], tr, g, a.mode, a.max_steps, cond_id=i + 1 + 1000 * a.stream,
                                       lam=a.lam, variant=a.variant, k_samples=a.k_samples))
        df = pd.concat(parts); frames.append(df)
        pd.concat(frames).to_csv(out, index=False)
        print(f"[{i+1}/{len(grid)}] {a.mode} tremor={tr*1000:g}mm knob={g:g} success={df.success.mean():.2f} "
              f"intent_success={df.intent_success.mean():.2f} first_block_ok={df.first_block_ok.mean():.2f} "
              f"dev={df.dev_mm.mean():.2f}mm gamma_eff={df.gamma_eff.mean():.3f} ({time.time()-t0:.0f}s)",
              flush=True)


if __name__ == "__main__":
    main()
