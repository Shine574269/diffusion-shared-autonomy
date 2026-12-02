"""Human-in-the-loop study: mouse teleoperation of Push-T with a diffusion copilot.

The participant pushes the T-block with the mouse. Every control tick (10 Hz) the mouse position is the
operator's command. Depending on the condition, the executed action is
    none        - the mouse position itself (plain teleoperation)
    fixed:G     - partial diffusion at a fixed level gamma = G (Yoneda et al., RSS 2023)
    adaptive:C  - the error-decomposed adaptive copilot of the paper with sensitivity C
Optionally a perturbation is added to the mouse command, using the paper's error models
(t<px>: tremor, i.i.d. Gaussian per tick; b<px>: constant bias of fixed length, random direction per trial).

The copilot runs in a background thread and replans as fast as the hardware allows; each tick executes the
newest plan, indexed by how many ticks have passed since that plan's observation. For real-time use on a CPU
the denoising loops use deterministic DDIM sub-stepping (--sampler ddim, default); with a CUDA GPU the exact
DDPM sampler of the paper's simulation can be used instead (--sampler ddpm).

Data written to <out>/<participant>/ :
    session.json   arguments, condition order, software versions
    steps.csv      one row per control tick (mouse, command, executed action, state, coverage, plan age, ...)
    trials.csv     one row per trial (success, completion time, max coverage, path length, deviation)
    ratings.csv    the in-app questionnaire after each assistance block (7-point items)

Keys: SPACE start / continue, R restart the current trial (logged as aborted), ESC save and quit.

Examples
    python teleop_pusht_sa.py --participant P01                       # the study session
    python teleop_pusht_sa.py --participant test --practice 0 --trials 1 --perturb n
    # headless self-test with a scripted operator instead of the mouse:
    SDL_VIDEODRIVER=dummy python teleop_pusht_sa.py --participant bot --bot operator_transformer.pt
"""
import argparse
import collections
import itertools
import json
import os
os.environ.setdefault("USE_FLAX", "NO")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pathlib
import platform
import sys
import threading
import time

import numpy as np
import pandas as pd
import pygame
import pymunk.pygame_util
import torch
from pymunk.vec2d import Vec2d

import matplotlib
import matplotlib.cm
if not hasattr(matplotlib.cm, "get_cmap"):                 # removed in matplotlib 3.9; used by the Push-T env
    matplotlib.cm.get_cmap = lambda name=None, lut=None: matplotlib.colormaps[name] if lut is None \
        else matplotlib.colormaps[name].resampled(lut)

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from diffusion_policy.env.pusht.pusht_keypoints_env import PushTKeypointsEnv   # noqa: E402
from eval_robust import load_policy                                            # noqa: E402
from shared_autonomy import _copilot_setup, _x0, copilot_denoise, copilot_adaptive   # noqa: E402

WS = 512.0
HUD = 56
QUESTIONS = [
    ("control",     "I felt in control of the robot.",                  "strongly disagree", "strongly agree"),
    ("helpful",     "The system helped me do the task.",                "strongly disagree", "strongly agree"),
    ("intent",      "The robot moved the way I intended.",              "strongly disagree", "strongly agree"),
    ("frustration", "How frustrated were you in this block?",           "not at all",        "extremely"),
]


# ============================================================================ fast copilot
class Copilot:
    """Partial-diffusion and adaptive assistance with a sampler fast enough for interactive use."""

    def __init__(self, policy, sampler="ddim", own_steps=10, min_partial_steps=2, lam=0.8, replan_ref=8):
        self.p = policy
        self.sampler = sampler
        self.own_steps = own_steps
        self.min_partial_steps = min_partial_steps
        self.lam = lam                  # EMA weight per `replan_ref` control ticks (8 = the simulation study)
        self.replan_ref = replan_ref
        self.dev = next(policy.parameters()).device
        self.abar = policy.noise_scheduler.alphas_cumprod.detach().cpu().double()
        self.Ttr = len(self.abar)
        self.To = policy.n_obs_steps
        self.start = self.To - 1
        self.gen = torch.Generator()
        self.reset(0)

    def reset(self, seed):
        self.gen.manual_seed(int(seed))
        self.state = {}

    # ---------------------------------------------------------------- DDIM primitives
    def _ddim(self, traj, ts, call, cond_data, cond_mask, active=None):
        """Deterministic DDIM from ts[0] down to clean, through the decreasing integer timesteps ts.
        active (B,) : per-sample start level; samples are only updated at timesteps <= their level."""
        for i, t in enumerate(ts):
            if cond_mask is not None:
                traj[cond_mask] = cond_data[cond_mask]
            eps = call(traj, torch.tensor(int(t), device=self.dev))
            a_t = float(self.abar[t])
            a_p = float(self.abar[ts[i + 1]]) if i + 1 < len(ts) else 1.0
            x0 = ((traj - (1 - a_t) ** 0.5 * eps) / a_t ** 0.5).clamp(-1, 1)
            eps = (traj - a_t ** 0.5 * x0) / (1 - a_t) ** 0.5
            new = a_p ** 0.5 * x0 + (1 - a_p) ** 0.5 * eps
            if active is None:
                traj = new
            else:
                traj = torch.where((active >= int(t)).view(-1, 1, 1), new, traj)
        if cond_mask is not None:
            traj[cond_mask] = cond_data[cond_mask]
        return traj

    def _steps_from(self, k, n):
        return np.unique(np.linspace(k, 0, max(1, n)).round().astype(int))[::-1]

    def _noise_to(self, x0, k):
        k = np.atleast_1d(k)
        a = torch.as_tensor(self.abar[k], dtype=x0.dtype, device=self.dev).view(-1, 1, 1)
        noise = torch.randn(x0.shape, generator=self.gen).to(self.dev)
        return a.sqrt() * x0 + (1 - a).sqrt() * noise

    def _own(self, call, cd, cm, shape):
        traj = torch.randn(shape, generator=self.gen).to(self.dev)
        return self._ddim(traj, self._steps_from(self.Ttr - 1, self.own_steps), call, cd, cm)

    # ---------------------------------------------------------------- assistance modes
    @torch.no_grad()
    def assist(self, mode, knob, obs, cmd, step=None):
        """obs (To, Do) raw, cmd (T, 2) raw -> (actions (T, 2) raw, gamma_eff).
        step: control tick of this replan; the bias EMA is discounted by the ticks elapsed since the last
        replan, so its time constant matches the simulation study whatever the replanning rate."""
        obs_t = torch.as_tensor(obs, dtype=torch.float32)[None]
        cmd_t = torch.as_tensor(cmd, dtype=torch.float32)[None]
        if self.sampler == "ddpm":                     # exact sampler of the simulation study
            if mode == "fixed":
                return copilot_denoise(self.p, obs_t, cmd_t, knob, self.gen, "self")[0].numpy(), knob
            a, g, self.state = copilot_adaptive(self.p, obs_t, cmd_t, knob, self.state, self.start, 8,
                                                self.gen, lam=self.lam)
            return a[0].numpy(), float(g[0])
        p = self.p
        nobs = p.normalizer["obs"].normalize(obs_t.to(self.dev))
        nact = p.normalizer["action"].normalize(cmd_t.to(self.dev))
        T, Da = nact.shape[1], nact.shape[2]
        cd, cm, call, _ = _copilot_setup(p, nobs, T, Da, self.dev)
        shape = (1, T, Da + (nobs.shape[-1] if cm is not None else 0))
        own = self._own(call, cd, cm, shape)
        if mode == "fixed":
            k = int(round(knob * (self.Ttr - 1)))
            g = knob
            nact_c, kb = nact, np.array([k])
        else:                                          # adaptive (same estimator as copilot_adaptive)
            H = 8
            res = (nact[:, self.start:self.start + H] - own[:, self.start:self.start + H, :Da]).cpu().numpy()
            m = res.mean(axis=1)
            hf = np.sqrt(((res - m[:, None]) ** 2).mean(axis=(1, 2)))
            st = self.state
            if st.get("b") is None:
                st["b"] = np.zeros_like(m); st["w"] = 0.0; st["last"] = None
            dt = self.replan_ref if (step is None or st["last"] is None) else max(1, step - st["last"])
            st["last"] = step
            lam = self.lam ** (dt / self.replan_ref)
            st["b"] = lam * st["b"] + (1 - lam) * m
            st["w"] = lam * st["w"] + (1 - lam)                # start-up (bias) correction
            b_hat = st["b"] / st["w"]
            nact_c = nact - torch.as_tensor(b_hat, dtype=nact.dtype, device=self.dev)[:, None, :]
            sig = np.sqrt(1.0 - self.abar.numpy())
            kb = np.searchsorted(sig, knob * hf).clip(0, self.Ttr - 1)
            k = int(kb[0]); g = k / (self.Ttr - 1)
        x0 = _x0(nact_c, nobs, own, self.To, cm, "self")
        if k > 0:
            n = max(self.min_partial_steps, int(np.ceil(self.own_steps * k / (self.Ttr - 1))))
            traj = self._ddim(self._noise_to(x0, kb), self._steps_from(k, n), call, cd, cm)
        else:
            traj = x0
        out = p.normalizer["action"].unnormalize(traj[..., :Da])[0].cpu().numpy()
        return out, g


# ============================================================================ background planner
Plan = collections.namedtuple("Plan", "step actions gamma_eff compute_s")


class Planner(threading.Thread):
    def __init__(self, copilot):
        super().__init__(daemon=True)
        self.cop = copilot
        self.cv = threading.Condition()
        self.job = None
        self.plan = None
        self.epoch = 0
        self.stop_flag = False
        self.n_plans = 0

    def new_trial(self, seed):
        with self.cv:
            self.epoch += 1
            self.job = None
            self.plan = None
            self.n_plans = 0
            self.cop.reset(seed)

    def submit(self, step, mode, knob, obs, cmd):
        with self.cv:
            self.job = (self.epoch, step, mode, knob, obs.copy(), cmd.copy())
            self.cv.notify()

    def latest(self):
        with self.cv:
            return self.plan

    def run(self):
        while True:
            with self.cv:
                while self.job is None and not self.stop_flag:
                    self.cv.wait()
                if self.stop_flag:
                    return
                epoch, step, mode, knob, obs, cmd = self.job
                self.job = None
            t0 = time.perf_counter()
            act, g = self.cop.assist(mode, knob, obs, cmd, step)
            dt = time.perf_counter() - t0
            with self.cv:
                if epoch == self.epoch:
                    self.plan = Plan(step, act, g, dt)
                    self.n_plans += 1

    def stop(self):
        with self.cv:
            self.stop_flag = True
            self.cv.notify()


# ============================================================================ scripted operator (self-test)
class Bot:
    """Stands in for the mouse in headless tests: the Transformer policy of the simulation study."""

    def __init__(self, ckpt, device):
        self.p, _ = load_policy(ckpt, device=device)
        self.dev = device
        self.chunk = None
        self.k = 0

    def reset(self):
        self.chunk = None

    def __call__(self, hist):
        To = self.p.n_obs_steps
        if self.chunk is None or self.k >= 8:
            arr = np.stack(hist[-To:]); Do = arr.shape[-1] // 2
            with torch.no_grad():
                out = self.p.predict_action({"obs": torch.from_numpy(arr[None, :, :Do].astype(np.float32)).to(self.dev),
                                             "obs_mask": torch.from_numpy(arr[None, :, Do:] > 0.5).to(self.dev)})
            self.chunk = out["action_pred"][0].cpu().numpy(); self.k = 0
        a = self.chunk[To - 1 + self.k]; self.k += 1
        return a


# ============================================================================ study session
def parse_condition(tok):
    if tok == "none":
        return ("none", 0.0)
    m, v = tok.split(":")
    assert m in ("fixed", "adaptive"), tok
    return (m, float(v))


def parse_perturb(tok):
    if tok == "n":
        return (0.0, 0.0)
    v = float(tok[1:])
    return {"t": (v, 0.0), "b": (0.0, v)}[tok[0]]


def counterbalanced(conds, pid_num):
    orders = list(itertools.permutations(range(len(conds))))
    return [conds[i] for i in orders[pid_num % len(orders)]]


class Session:
    def __init__(self, a):
        self.a = a
        self.out = pathlib.Path(a.out) / a.participant
        self.out.mkdir(parents=True, exist_ok=True)
        dev = a.device
        if dev == "auto":
            dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.dev = dev
        if dev == "cpu":
            torch.set_num_threads(max(1, (os.cpu_count() or 2) - 1))
        policy, _ = load_policy(a.copilot, device=dev)
        self.cop = Copilot(policy, sampler=a.sampler, own_steps=a.own_steps, min_partial_steps=a.min_partial_steps)
        self.planner = Planner(self.cop); self.planner.start()
        self.bot = Bot(a.bot, dev) if a.bot else None
        kp = PushTKeypointsEnv.genenerate_keypoint_manager_params()
        self.env = PushTKeypointsEnv(legacy=True, keypoint_visible_rate=1.0, agent_keypoints=False,
                                     render_action=False, **kp)
        self.To = policy.n_obs_steps
        self.T = policy.horizon
        pygame.init()
        self.win = pygame.display.set_mode((int(WS), int(WS) + HUD))
        pygame.display.set_caption("Push-T teleoperation study")
        self.font = pygame.font.SysFont("arial", 18)
        self.big = pygame.font.SysFont("arial", 26, bold=True)
        self.clock = pygame.time.Clock()
        self.step_rows, self.trial_rows, self.rating_rows = [], [], []
        self._load_existing()
        self._warmup()

    def _load_existing(self):
        for name, rows in (("steps", self.step_rows), ("trials", self.trial_rows), ("ratings", self.rating_rows)):
            f = self.out / f"{name}.csv"
            if f.exists():
                rows.extend(pd.read_csv(f).to_dict("records"))

    def _warmup(self):
        """Run the copilot once per condition so the first trial does not pay for lazy initialisation."""
        self.env.seed(0); o = self.env.reset(); Do = o.shape[0] // 2
        obs = np.repeat(o[None, :Do], self.To, 0).astype(np.float32)
        cmd = np.repeat(np.array(self.env.agent.position, dtype=np.float32)[None], self.T, 0)
        t = {}
        for m, k in (("fixed", 0.2), ("adaptive", 1.0)):
            t0 = time.perf_counter(); self.cop.assist(m, k, obs, cmd); self.cop.reset(0)
            t[m] = time.perf_counter() - t0
        self.plan_time = t
        print(f"device={self.dev} sampler={self.a.sampler}  plan time: "
              + ", ".join(f"{m} {v*1000:.0f} ms" for m, v in t.items()), flush=True)

    # ---------------------------------------------------------------- persistence
    def save(self):
        for name, rows in (("steps", self.step_rows), ("trials", self.trial_rows), ("ratings", self.rating_rows)):
            if rows:
                pd.DataFrame(rows).to_csv(self.out / f"{name}.csv", index=False)

    # ---------------------------------------------------------------- drawing
    def draw(self, hud_left, hud_right="", banner=None, sub=None, cursor=None):
        self.env._render_frame("rgb_array")                 # draws into env.screen (512x512 surface)
        self.win.fill((235, 235, 235))
        self.win.blit(self.env.screen, (0, 0))
        if cursor is not None and self.a.show_cursor_marker:
            pygame.draw.circle(self.win, (200, 40, 40), (int(cursor[0]), int(cursor[1])), 4, 1)
        self.win.blit(self.font.render(hud_left, True, (30, 30, 30)), (10, int(WS) + 8))
        if hud_right:
            s = self.font.render(hud_right, True, (30, 30, 30))
            self.win.blit(s, (int(WS) - s.get_width() - 10, int(WS) + 8))
        if banner:
            box = pygame.Surface((int(WS), 120), pygame.SRCALPHA); box.fill((255, 255, 255, 220))
            self.win.blit(box, (0, int(WS) / 2 - 60))
            s = self.big.render(banner, True, (20, 20, 20))
            self.win.blit(s, ((WS - s.get_width()) / 2, WS / 2 - 40))
            if sub:
                s = self.font.render(sub, True, (60, 60, 60))
                self.win.blit(s, ((WS - s.get_width()) / 2, WS / 2 + 8))
        pygame.display.flip()

    def events(self):
        keys = set()
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                keys.add("esc")
            elif e.type == pygame.KEYDOWN:
                keys.add({pygame.K_ESCAPE: "esc", pygame.K_SPACE: "space", pygame.K_r: "r"}.get(e.key, e.unicode))
        if "esc" in keys:
            raise KeyboardInterrupt
        return keys

    def wait_space(self, banner, sub=None, hud=""):
        if self.bot:
            return
        while "space" not in self.events():
            self.draw(hud, banner=banner, sub=sub)
            self.clock.tick(30)

    def mouse(self):
        x, y = pygame.mouse.get_pos()
        p = pymunk.pygame_util.from_pygame(Vec2d(x, y), self.env.screen)
        return np.array([p.x, p.y], dtype=np.float64), (x, y)

    # ---------------------------------------------------------------- one trial
    def trial(self, info):
        a = self.a
        mode, knob = info["mode"], info["knob"]
        tremor, bias = info["tremor"], info["bias"]
        seed = info["seed"]
        rng = np.random.default_rng([seed, 7])
        th = rng.uniform(0, 2 * np.pi)
        bias_vec = bias * np.array([np.cos(th), np.sin(th)])
        self.env.seed(seed)
        o = self.env.reset()
        Do = o.shape[0] // 2
        hist = [o] * self.To
        self.planner.new_trial(seed * 31 + 1)
        if self.bot:
            self.bot.reset()
        label = info["label"]
        hud = f"{label}   trial {info['trial_in_block']}/{info['n_in_block']}"

        # start when the cursor touches the agent (as in the original Push-T demo tool)
        if not self.bot:
            while True:
                keys = self.events()
                m, pix = self.mouse()
                if np.linalg.norm(m - np.array(self.env.agent.position)) < 20:
                    break
                self.draw(hud, "move the cursor onto the blue disc to start", cursor=pix)
                self.clock.tick(30)

        cmd_hist = []
        max_cov, success, t_success = 0.0, False, np.nan
        path, dev_cmd, dev_mouse = 0.0, [], []
        prev_a = np.array(self.env.agent.position)
        rows = []
        t0 = time.perf_counter()
        aborted = False
        n_steps = int(a.max_time * 10)
        for step in range(n_steps):
            keys = self.events()
            if "r" in keys:
                aborted = True
                break
            if self.bot:
                mouse = np.asarray(self.bot(hist), dtype=np.float64); pix = tuple(mouse.astype(int))
            else:
                mouse, pix = self.mouse()
            cmd_now = mouse + bias_vec + (rng.normal(0, tremor, 2) if tremor > 0 else 0.0)
            cmd_now = np.clip(cmd_now, 0, WS)
            cmd_hist.append(cmd_now)
            # operator chunk on the copilot's index convention: index To-1 is the current tick
            past = cmd_hist[-self.To:]
            past = [past[0]] * (self.To - len(past)) + past
            fut = [cmd_now] * (self.T - self.To)
            if a.future_cmd == "extrapolate" and len(cmd_hist) >= 3:
                v = (cmd_hist[-1] - cmd_hist[-3]) / 2
                fut = [np.clip(cmd_now + v * (i + 1) * a.extrap_decay ** i, 0, WS) for i in range(self.T - self.To)]
            chunk = np.asarray(past + fut, dtype=np.float32)
            obs = np.stack(hist[-self.To:])[:, :Do].astype(np.float32)

            plan_age, g_eff, plan_ms = np.nan, np.nan, np.nan
            if mode == "none":
                act = cmd_now
            else:
                if not a.sync:
                    self.planner.submit(step, mode, knob, obs, chunk)
                elif step % a.sync == 0:        # replan every `sync` ticks and wait (deterministic self-test)
                    self.planner.submit(step, mode, knob, obs, chunk)
                    while (pl := self.planner.latest()) is None or pl.step != step:
                        time.sleep(0.001)
                pl = self.planner.latest()
                if pl is not None and step - pl.step <= self.T - self.To:
                    idx = self.To - 1 + (step - pl.step)
                    act = np.clip(pl.actions[idx], 0, WS)
                    plan_age, g_eff, plan_ms = step - pl.step, pl.gamma_eff, pl.compute_s * 1000
                else:
                    act = cmd_now               # no fresh plan yet: pass the command through
            o, r, done, _ = self.env.step(act)
            hist.append(o)
            path += float(np.linalg.norm(np.array(self.env.agent.position) - prev_a))
            prev_a = np.array(self.env.agent.position)
            max_cov = max(max_cov, r)
            dev_cmd.append(float(np.linalg.norm(act - cmd_now)))
            dev_mouse.append(float(np.linalg.norm(act - mouse)))
            tt = time.perf_counter() - t0
            bp = self.env.block.position
            rows.append({**{k: info[k] for k in ("participant", "block", "trial", "label", "mode", "knob",
                                                  "tremor", "bias", "seed")},
                         "step": step, "t": tt, "mouse_x": mouse[0], "mouse_y": mouse[1],
                         "cmd_x": cmd_now[0], "cmd_y": cmd_now[1], "act_x": act[0], "act_y": act[1],
                         "agent_x": self.env.agent.position[0], "agent_y": self.env.agent.position[1],
                         "block_x": bp[0], "block_y": bp[1], "block_th": self.env.block.angle,
                         "coverage": r, "plan_age": plan_age, "gamma_eff": g_eff, "plan_ms": plan_ms,
                         **{f"obs{i}": float(v) for i, v in enumerate(obs[-1])}})   # copilot's view at this tick
            if (r >= 0.95 or done) and not success:      # same criterion as the simulation study
                success, t_success = True, tt
            self.draw(hud, f"{tt:4.1f} s   coverage {100 * r:3.0f}%", cursor=pix)
            if not a.no_realtime:
                self.clock.tick(10)
            if success:
                break
        dur = time.perf_counter() - t0
        self.step_rows.extend(rows)
        g = [r_["gamma_eff"] for r_ in rows if not np.isnan(r_["gamma_eff"])]
        ages = [r_["plan_age"] for r_ in rows if not np.isnan(r_["plan_age"])]
        res = {**info, "aborted": aborted, "success": success, "time_to_success": t_success, "duration": dur,
               "n_steps": len(rows), "max_coverage": max_cov, "path_length": path,
               "dev_exec_cmd": float(np.mean(dev_cmd)) if dev_cmd else np.nan,
               "dev_exec_mouse": float(np.mean(dev_mouse)) if dev_mouse else np.nan,
               "gamma_eff_mean": float(np.mean(g)) if g else np.nan,
               "plan_age_mean": float(np.mean(ages)) if ages else np.nan,
               "passthrough_frac": (1 - len(ages) / max(1, len(rows))) if mode != "none" else np.nan,
               "achieved_hz": len(rows) / dur if dur > 0 else np.nan}
        self.trial_rows.append(res)
        self.save()
        print(f"[{info['label']}] trial {info['trial']} seed={seed} mode={mode}:{knob:g} tremor={tremor:g} "
              f"bias={bias:g} success={success} cov={max_cov:.2f} time={t_success if success else dur:.1f}s "
              f"dev={res['dev_exec_cmd']:.1f}px gamma_eff={res['gamma_eff_mean']:.3f} "
              f"plan_age={res['plan_age_mean']:.2f} hz={res['achieved_hz']:.1f}", flush=True)
        if not self.bot:
            msg = "Success!" if success else ("Restarting trial" if aborted else "Time is up")
            self.wait_space(msg, "press SPACE to continue")
        return res

    # ---------------------------------------------------------------- questionnaire
    def questionnaire(self, block, label, cond):
        if self.bot or self.a.no_questionnaire:
            return
        ans = {}
        for qi, (key, text, lo, hi) in enumerate(QUESTIONS):
            while True:
                keys = self.events()
                d = [k for k in keys if k in list("1234567")]
                if d:
                    ans[key] = int(d[0]); break
                self.win.fill((250, 250, 250))
                y = 120
                for line in (f"About {label}  (question {qi + 1}/{len(QUESTIONS)})", "", text, "",
                             f"1 = {lo}   ...   7 = {hi}", "", "press a number key 1-7"):
                    s = (self.big if line == text else self.font).render(line, True, (20, 20, 20))
                    self.win.blit(s, ((WS - s.get_width()) / 2, y)); y += 36
                pygame.display.flip(); self.clock.tick(30)
        self.rating_rows.append({"participant": self.a.participant, "block": block, "label": label,
                                 "mode": cond[0], "knob": cond[1], **ans})
        self.save()

    # ---------------------------------------------------------------- whole session
    def run(self):
        a = self.a
        conds = [parse_condition(c) for c in a.conditions.split(",")]
        perts = [parse_perturb(p) for p in a.perturb.split(",")]
        pid_num = int("".join(ch for ch in a.participant if ch.isdigit()) or 0)
        order = counterbalanced(conds, pid_num) if not a.fixed_order else conds
        # the same (layout seed, perturbation) list in every block -> blocks differ only in assistance
        cells = [(p, j) for j in range(a.trials) for p in perts]
        rng = np.random.default_rng(1000 + pid_num)
        cells = [cells[i] for i in rng.permutation(len(cells))]
        seeds = [a.seed0 + j * len(perts) + perts.index(p) for p, j in cells]
        meta = {"args": vars(a), "order": order, "cells": cells, "seeds": seeds, "device": self.dev,
                "plan_time_s": self.plan_time, "python": platform.python_version(), "torch": torch.__version__,
                "platform": platform.platform(), "started": time.strftime("%Y-%m-%d %H:%M:%S")}
        (self.out / "session.json").write_text(json.dumps(meta, indent=2, default=str))
        done = {(r["block"], r["trial"]) for r in self.trial_rows if not r.get("aborted", False)}
        base = {"participant": a.participant}
        try:
            # practice: unassisted, unperturbed, its own layouts
            for i in range(a.practice):
                if ("practice", i) in done:
                    continue
                self.wait_space("Practice", f"trial {i + 1} of {a.practice}: push the T onto the green target")
                info = {**base, "block": "practice", "trial": i, "label": "Practice", "mode": "none",
                        "knob": 0.0, "tremor": 0.0, "bias": 0.0, "seed": a.seed0 + 900 + i,
                        "trial_in_block": i + 1, "n_in_block": a.practice}
                while self.trial(info)["aborted"]:
                    pass
            for bi, cond in enumerate(order):
                label = f"Mode {'ABCDEFGH'[bi]}"
                self.wait_space(f"Block {bi + 1} of {len(order)}: {label}",
                                f"{len(cells)} trials - press SPACE to begin")
                for ti, ((tremor, bias), _) in enumerate(cells):
                    if (bi, ti) in done:
                        continue
                    info = {**base, "block": bi, "trial": ti, "label": label, "mode": cond[0], "knob": cond[1],
                            "tremor": tremor, "bias": bias, "seed": seeds[ti],
                            "trial_in_block": ti + 1, "n_in_block": len(cells)}
                    while self.trial(info)["aborted"]:
                        pass
                self.questionnaire(bi, label, cond)
            self.wait_space("All done - thank you!", "press SPACE to close")
        except KeyboardInterrupt:
            print("stopped by user; data saved", flush=True)
        finally:
            self.save()
            self.planner.stop()
            pygame.quit()
        print("data in", self.out.resolve())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--participant", required=True, help="ID such as P01 (its number sets the condition order)")
    ap.add_argument("--copilot", default=str(HERE / "models" / "copilot_cnn.pt"))
    ap.add_argument("--conditions", default="none,fixed:0.1,adaptive:2",
                    help="comma list of none | fixed:<gamma> | adaptive:<c>; one block each, counterbalanced")
    ap.add_argument("--perturb", default="n,t20",
                    help="perturbations mixed within every block: n | t<px> tremor | b<px> bias")
    ap.add_argument("--trials", type=int, default=4, help="trials per perturbation per block")
    ap.add_argument("--practice", type=int, default=3)
    ap.add_argument("--max-time", type=float, default=45.0, help="seconds per trial")
    ap.add_argument("--seed0", type=int, default=50000)
    ap.add_argument("--fixed-order", action="store_true", help="do not counterbalance the block order")
    ap.add_argument("--future-cmd", default="hold", choices=["hold", "extrapolate"],
                    help="how the operator chunk is filled beyond the current tick")
    ap.add_argument("--extrap-decay", type=float, default=0.8)
    ap.add_argument("--sampler", default="ddim", choices=["ddim", "ddpm"])
    ap.add_argument("--own-steps", type=int, default=10, help="DDIM steps for the copilot's own plan")
    ap.add_argument("--min-partial-steps", type=int, default=2,
                    help="minimum DDIM steps for the partial denoise (otherwise the own plan's step density)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default=str(HERE / "study_data"))
    ap.add_argument("--show-cursor-marker", action="store_true", help="draw a ring at the raw mouse position")
    ap.add_argument("--no-questionnaire", action="store_true")
    ap.add_argument("--bot", default=None, help="checkpoint of a scripted operator replacing the mouse (testing)")
    ap.add_argument("--sync", type=int, default=0, help="replan every N ticks and wait for it (testing)")
    ap.add_argument("--no-realtime", action="store_true", help="do not throttle to 10 Hz (testing)")
    a = ap.parse_args()
    Session(a).run()


if __name__ == "__main__":
    main()
