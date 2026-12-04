# When does the copilot listen? Error structure and intent fidelity in diffusion-based shared autonomy

Code and results for a study of partial-diffusion shared autonomy (Yoneda et al., RSS 2023). A teleoperator's
command chunk is noised to a level γ and denoised by a pretrained Diffusion Policy (Chi et al., RSS 2023). The
study asks how the right amount of assistance depends on the *structure* of the operator's error, and how much of
the operator's intent survives.

- **Tasks.** Push-T (planar pushing), robomimic Can (3-D pick-and-place) and multimodal BlockPush. In BlockPush the
  copilot does not know which of four valid ways of solving the task the operator wants.
- **Operator errors.** Tremor (zero-mean jitter), constant bias and latency on Push-T; tremor and bias on Can; tremor
  on BlockPush. They are injected into a simulated operator; a mouse-teleoperation app is provided for real people.
- **Adaptive copilot.** Splits the operator–copilot residual into a persistent part, which is estimated and
  subtracted, and a high-frequency part, which sets the diffusion level. A latency-aware variant also estimates the
  operator's delay. It cancels a constant offset by construction, does not beat the best fixed diffusion ratio on
  success, and its bias estimate fails when the offset drifts.

![Success vs intent deviation on Push-T](figures/fig_pareto.png)

## Status

The paper is in preparation. All simulation results are in `results/`; the human study is in preparation.

- `results/round3_*`, `results/can_*`: one parameter per method across all error settings (Push-T, Can).
- `results/round4/`: ablations of the adaptive copilot, the latency-aware variant, and the per-setting oracle.
- `results/round6/`: drifting bias (the adaptive copilot's bias estimate fails when the offset turns; fixed gamma does not) and the number of candidates K for intent selection, with compute time.
- `results/round7/`: selection anchored at an inferred goal on BlockPush. Because the scripted operator is also the
  likelihood model, a correct inference makes the anchor equal to the operator's clean command; this keeps the intended
  solution in 43% of episodes, no better than anchoring at the noisy command.
- `results/round8/`: three repeat runs (new initial states and noise streams) of the key BlockPush comparison.
- `results/theory/`: the linear-Gaussian (Wiener-filter) check on the real copilot.
- `results/blockpush/`, `results/round5/`: goal ambiguity. Pooled over four runs, plain partial diffusion at its best
  ratio (gamma = 0.2) succeeds in 93% of episodes but only 40% are done the way the operator intended (28% at gamma = 0.4);
  intent-anchored selection (best of N = 8, gamma = 0.4) reaches 97.5% / 44.5% (run means 42-48%).

![BlockPush: success vs intent](figures/fig_blockpush.png)

## Setup

The scripts run inside a checkout of the original Diffusion Policy code and use its public checkpoints.

```bash
git clone https://github.com/real-stanford/diffusion_policy
git clone https://github.com/Shine574269/diffusion-shared-autonomy
cp -r diffusion-shared-autonomy/dp_robust diffusion_policy/
cd diffusion_policy
# (matplotlib >= 3.9 is handled by a shim in eval_robust.py; matplotlib_compat.patch is kept for reference)
pip install "diffusers==0.11.1" "huggingface_hub==0.25.2" "gym==0.26.2" "pymunk>=6.4,<7" pygame \
    "zarr<3" einops dill "hydra-core==1.3.2" shapely scikit-image pandas matplotlib scipy
# BlockPush additionally: pybullet absl-py six; robomimic Can: robosuite (cheng-chi fork), robomimic 0.2.0, free-mujoco-py
```

Checkpoints come from the [Diffusion Policy experiment data](https://diffusion-policy.cs.columbia.edu/data/experiments/low_dim/):

| Task | Copilot | Operator |
| --- | --- | --- |
| Push-T | `pusht/diffusion_policy_cnn` | `pusht/diffusion_policy_transformer` |
| Can | `can_ph/diffusion_policy_transformer/train_0` | `.../train_1` |
| BlockPush | `block_pushing/diffusion_policy_transformer/train_0` | scripted oracle |

`dp_robust/export_portable.py` converts a training checkpoint into a small, portable file.

## Main scripts (`dp_robust/`)

| Script | What it does |
| --- | --- |
| `shared_autonomy.py` | Push-T rollouts. Modes: partial diffusion, low-pass, blending, adaptive (ablation variants `--variant full / nobias / biasonly / lag`) |
| `shared_autonomy_rm.py`, `robomimic_env.py` | The same on robomimic Can |
| `blockpush_sa.py` | Multimodal BlockPush. The scripted operator is told one of four solution orders; reports success and *intent success* |
| `run_sweeps.py` | Parallel sweeps (`--plan main / control / round3 / round4 / blockpush / round5`–`round8`) |
| `toy_theory.py` | Linear-Gaussian (Wiener-filter) account of partial diffusion, checked on the real copilot |
| `analyze_round3.py`, `analyze_round4.py`, `analyze_round8.py`, `analyze_can.py` | Tables and figures |
| `teleop_pusht_sa.py` | Mouse teleoperation app for the human study. Async copilot, DDIM sampling for real time, full logging |
| `analyze_study.py`, `analyze_human_error.py` | Study summary. Measures a real operator's tremor, bias and lag against the copilot |

Example:

```bash
python dp_robust/shared_autonomy.py --copilot-ckpt copilot_cnn.pt --operator-ckpt operator_transformer.pt \
    --mode adaptive --settings n,t20,b80,l4 --gamma 2 --n-seeds 100 --future-obs self --out results/adaptive.csv
```

## Human study

`human_study/` holds the Windows launchers. The study protocol is in `human_study/README_zh.md` (Chinese). The
launchers expect the layout of the packaged bundle (`diffusion_policy/` and `dp_robust/` side by side, with models
in `dp_robust/models/`).

## Acknowledgements

This work builds on [Diffusion Policy](https://github.com/real-stanford/diffusion_policy) (MIT License) and uses its
environments and pretrained checkpoints. Its partial-diffusion assistance follows Yoneda et al., *To the Noise and
Back: Diffusion for Shared Autonomy*, RSS 2023.
