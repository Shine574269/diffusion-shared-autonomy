"""Launch the full shared-autonomy sweep as parallel worker processes (one per error type),
spread round-robin over the visible GPUs. Each worker writes its own CSV and log, and the
CSV is checkpointed after every condition, so partial results survive an interruption.

usage: python run_sweeps.py --ckpt-dir DIR --out-dir DIR [--n-seeds 200] [--only tremor,bias]
"""
import argparse
import os
import pathlib
import subprocess
import sys
import time

GAMMA = "0,0.05,0.1,0.2,0.4,0.6,0.8,1"
SWEEPS = {
    "tremor":  ["--tremor", "0,10,20,40"],
    "latency": ["--latency", "2,4,8"],          # latency 0 is covered by the tremor sweep (tremor 0)
    "bias":    ["--bias", "20,40,80"],          # bias 0 likewise
}
# control experiment: (a) operator = the copilot's own CNN policy, so the operator's intent lies on the
# copilot's learned distribution; (b) Transformer operator but with the copilot's own predicted future obs.
CNN_OP = ["--operator-ckpt-name", "copilot_cnn.pt", "--operator-label", "cnn_self", "--future-obs", "self"]
TR_SELF = ["--operator-label", "transformer", "--future-obs", "self"]
CONTROL = {
    "ctl_cnnop_none":   CNN_OP + [],
    "ctl_cnnop_tremor": CNN_OP + ["--tremor", "40"],
    "ctl_cnnop_bias":   CNN_OP + ["--bias", "80"],
    "ctl_trself_none":   TR_SELF + [],
    "ctl_trself_tremor": TR_SELF + ["--tremor", "40"],
    "ctl_trself_bias":   TR_SELF + ["--bias", "80"],
}
# round 3: corrected partial diffusion on a fine gamma grid, three baselines and the adaptive method,
# each over all ten error settings (gamma = 0 and 1 come from run 1).
ALL = "n,t10,t20,t40,b20,b40,b80,l2,l4,l8"
SELF = ["--future-obs", "self"]
ROUND3 = {   # balanced so that every worker carries a similar load (~5 h on Kaggle 2xT4 / 4 CPUs)
    "r3_diff_a":   SELF + ["--mode", "diffusion", "--settings", "n,t10,t20,t40,b20", "--gamma", "0.02,0.05,0.1,0.2", "--n-seeds", "100"],
    "r3_diff_b":   SELF + ["--mode", "diffusion", "--settings", "b40,b80,l2,l4,l8", "--gamma", "0.02,0.05,0.1,0.2", "--n-seeds", "100"],
    "r3_base":     ["--mode", "lowpass", "--settings", ALL, "--gamma", "0.2,0.4,0.6", "--n-seeds", "100"],
    "r3_blend":    ["--mode", "blend", "--settings", ALL, "--gamma", "0.25,0.5,0.75", "--n-seeds", "100"],
    "r3_adapt_a":  SELF + ["--mode", "adaptive", "--settings", "n,t10,t20,t40,b20", "--gamma", "0.5,1,2"],
    "r3_adapt_b":  SELF + ["--mode", "adaptive", "--settings", "b40,b80,l2,l4,l8", "--gamma", "0.5,1,2"],
}
# round 4: ablations of the adaptive copilot (c = 2) and the latency-aware variant; every job runs the same
# settings in the same order, so error realisations are paired across variants (same cond_id and seeds).
AB_SET = "n,t20,t40,b40,b80,l2,l4,l8"
AB = SELF + ["--mode", "adaptive", "--settings", AB_SET, "--gamma", "2", "--n-seeds", "100"]
ROUND4 = {
    "r4_full":     AB + ["--variant", "full"],
    "r4_lag":      AB + ["--variant", "lag"],
    "r4_nobias":   AB + ["--variant", "nobias"],
    "r4_biasonly": AB + ["--variant", "biasonly"],
    "r4_lam05":    AB + ["--variant", "full", "--lam", "0.5"],
    "r4_lam095":   AB + ["--variant", "full", "--lam", "0.95"],
}
# BlockPush (goal ambiguity): run by blockpush_sa.py, 50 episodes per condition
BP_SET = "n,t5,t10,t20"
BLOCKPUSH = {
    "bp_diff_lo":  ["--mode", "diffusion", "--settings", BP_SET, "--gamma", "0,0.05,0.1"],
    "bp_diff_mid": ["--mode", "diffusion", "--settings", BP_SET, "--gamma", "0.2,0.4"],
    "bp_diff_hi":  ["--mode", "diffusion", "--settings", BP_SET, "--gamma", "0.6,1"],
    "bp_blend":    ["--mode", "blend", "--settings", BP_SET, "--gamma", "0.5"],
    "bp_adapt":    ["--mode", "adaptive", "--settings", BP_SET, "--gamma", "1,2"],
}
# round 5: intent-anchored selection (best of K partial-diffusion candidates)
ROUND5 = {
    "bp_sel_02":  ["--mode", "select", "--settings", BP_SET, "--gamma", "0.2", "--k-samples", "8"],
    "bp_sel_04":  ["--mode", "select", "--settings", BP_SET, "--gamma", "0.4", "--k-samples", "8"],
    "bp_sel_06":  ["--mode", "select", "--settings", BP_SET, "--gamma", "0.6", "--k-samples", "8"],
    "bp_sel_10":  ["--mode", "select", "--settings", BP_SET, "--gamma", "1", "--k-samples", "8"],
    "r5_seldb_02": SELF + ["--mode", "select_debias", "--settings", "n,t40,b80,l8", "--gamma", "0.2",
                           "--k-samples", "4", "--n-seeds", "50"],
    "r5_seldb_04": SELF + ["--mode", "select_debias", "--settings", "n,t40,b80,l8", "--gamma", "0.4",
                           "--k-samples", "4", "--n-seeds", "50"],
}
# round 6: drifting bias on Push-T (direction turns once per 300 or 60 steps; 100 episodes) and the number of
# candidates K for intent selection on BlockPush (gamma = 0.4, tremor 10 mm, 50 episodes)
DRIFT = ["--settings", "b40,b80"]
ROUND6 = {
    "r6_slow_diff": SELF + DRIFT + ["--drift-period", "300", "--mode", "diffusion", "--gamma", "0.1,0.2", "--n-seeds", "100"],
    "r6_slow_ad":   SELF + DRIFT + ["--drift-period", "300", "--mode", "adaptive", "--gamma", "2", "--n-seeds", "100"],
    "r6_fast_diff": SELF + DRIFT + ["--drift-period", "60", "--mode", "diffusion", "--gamma", "0.1,0.2", "--n-seeds", "100"],
    "r6_fast_ad":   SELF + DRIFT + ["--drift-period", "60", "--mode", "adaptive", "--gamma", "2", "--n-seeds", "100"],
    "r6_seldb":     SELF + DRIFT + ["--drift-period", "300", "--mode", "select_debias", "--gamma", "0.2", "--k-samples", "4",
                                    "--n-seeds", "50"],
    "bp_k2":  ["--mode", "select", "--settings", "t10", "--gamma", "0.4", "--k-samples", "2"],
    "bp_k4":  ["--mode", "select", "--settings", "t10", "--gamma", "0.4", "--k-samples", "4"],
    "bp_k16": ["--mode", "select", "--settings", "t10", "--gamma", "0.4", "--k-samples", "16"],
    "bp_k8t": ["--mode", "select", "--settings", "t10", "--gamma", "0.4", "--k-samples", "8"],
    "bp_k1t": ["--mode", "diffusion", "--settings", "t10", "--gamma", "0.4"],
}
# round 7: goal inference on BlockPush. The learned copilot is steered towards the goal inferred from the operator's
# commands (Bayesian belief over the four orders with a goal-conditioned expert as the likelihood model)
GS = ["--mode", "goalsel", "--k-samples", "8"]
ROUND7 = {
    "bp_gs04_n":   GS + ["--settings", "n", "--gamma", "0.4"],
    "bp_gs04_t5":  GS + ["--settings", "t5", "--gamma", "0.4"],
    "bp_gs04_t10": GS + ["--settings", "t10", "--gamma", "0.4"],
    "bp_gs04_t20": GS + ["--settings", "t20", "--gamma", "0.4"],
    "bp_gs10_t10": GS + ["--settings", "t10", "--gamma", "1"],
    "bp_gs10_t20": GS + ["--settings", "t20", "--gamma", "1"],
}
# round 8: repeat runs of the key BlockPush comparison (review 2 found run-to-run variance in intent success).
# Three new streams: new episode seeds (start seed) and new noise / sampler streams; 50 episodes per cell each.
ROUND8 = {}
for _s, _st in ((1, 210000), (2, 220000), (3, 230000)):
    _r = ["--settings", BP_SET, "--start-seed", str(_st), "--stream", str(_s)]
    ROUND8[f"bp_r8_sel_s{_s}"] = ["--mode", "select", "--gamma", "0.4", "--k-samples", "8", *_r]
    ROUND8[f"bp_r8_diff_s{_s}"] = ["--mode", "diffusion", "--gamma", "0.2,0.4", *_r]
PLANS = {"main": SWEEPS, "control": CONTROL, "round3": ROUND3, "round4": ROUND4, "blockpush": BLOCKPUSH,
         "round5": ROUND5, "round6": ROUND6, "round7": ROUND7, "round8": ROUND8}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-seeds", type=int, default=200)
    ap.add_argument("--gamma", default=GAMMA)
    ap.add_argument("--plan", choices=list(PLANS), default="main")
    ap.add_argument("--only", default=None, help="comma list of job names (default: all jobs of the plan)")
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--poll", type=int, default=120, help="seconds between progress lines")
    args = ap.parse_args()

    here = pathlib.Path(__file__).resolve().parent
    ck = pathlib.Path(args.ckpt_dir)
    out = pathlib.Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    try:
        import torch
        n_gpu = torch.cuda.device_count()
    except Exception:
        n_gpu = 0

    procs = []
    jobs = PLANS[args.plan]
    names = args.only.split(",") if args.only else list(jobs)
    for i, name in enumerate(names):
        env = dict(os.environ)
        if n_gpu:
            env["CUDA_VISIBLE_DEVICES"] = str(i % n_gpu)
        env["PYTHONUNBUFFERED"] = "1"
        env["OMP_NUM_THREADS"] = "1"
        extra = list(jobs[name])
        op_name = "operator_transformer.pt"
        if "--operator-ckpt-name" in extra:
            j = extra.index("--operator-ckpt-name"); op_name = extra[j + 1]; del extra[j:j + 2]
        if args.plan == "blockpush" or name.startswith("bp_"):
            cmd = [sys.executable, str(here / "blockpush_sa.py"), "--copilot-ckpt", str(ck / "bp_tr0.ckpt"),
                   "--n-seeds", "50", "--out", str(out / f"sweep_{name}.csv"), *extra]
        else:
            cmd = [sys.executable, str(here / "shared_autonomy.py"),
                   "--copilot-ckpt", str(ck / "copilot_cnn.pt"),
                   "--operator-ckpt", str(ck / op_name),
                   "--n-seeds", str(args.n_seeds), "--gamma", args.gamma, "--max-steps", str(args.max_steps),
                   "--out", str(out / f"sweep_{name}.csv"), *extra]
        log = open(out / f"sweep_{name}.log", "w")
        procs.append((name, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env), log))
        print(f"started {name} on GPU {env.get('CUDA_VISIBLE_DEVICES', 'cpu')}", flush=True)

    t0 = time.time()
    while any(p.poll() is None for _, p, _ in procs):
        time.sleep(args.poll)
        status = []
        for name, p, _ in procs:
            lines = [l for l in open(out / f"sweep_{name}.log").read().splitlines() if l.startswith("[")]
            status.append(f"{name}: {lines[-1].split(']')[0][1:] if lines else '0/?'}")
        print(f"[{(time.time()-t0)/60:5.1f} min] " + " | ".join(status), flush=True)
    for name, p, log in procs:
        log.close()
        print(f"{name}: exit {p.returncode}")
    if any(p.returncode for _, p, _ in procs):
        sys.exit(1)


if __name__ == "__main__":
    main()
