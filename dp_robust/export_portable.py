"""Convert a (slim) Diffusion Policy checkpoint into a portable file that loads with
torch.load(weights_only=True): resolved policy config as YAML + plain EMA tensors.
No dill / pickled OmegaConf objects, so it works across torch / omegaconf versions.

usage: python export_portable.py IN.ckpt OUT.pt
"""
import sys

import torch
from omegaconf import OmegaConf

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from eval_robust import load_policy  # noqa: E402  (registers the "eval" resolver)


def main(src, dst):
    import dill
    payload = torch.load(open(src, "rb"), pickle_module=dill, map_location="cpu")
    cfg = payload["cfg"]
    slim = OmegaConf.create({
        "policy": OmegaConf.to_container(cfg.policy, resolve=True),
        "n_obs_steps": int(cfg.n_obs_steps),
        "horizon": int(cfg.horizon),
        "n_action_steps": int(cfg.n_action_steps),
        "name": str(cfg.get("name", "")),
    })
    policy, _ = load_policy(src)
    state_dict = {k: v.detach().cpu().contiguous() for k, v in policy.state_dict().items()}
    torch.save({"cfg_yaml": OmegaConf.to_yaml(slim), "state_dict": state_dict}, dst)
    # round-trip check
    p2, _ = load_policy(dst)
    for k, v in p2.state_dict().items():
        assert torch.equal(v, state_dict[k]), k
    print(f"wrote {dst}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
