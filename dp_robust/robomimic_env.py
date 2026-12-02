"""Robomimic Can (proficient-human) low-dim environment as used by Diffusion Policy, built without the
dataset file: env metadata is the robosuite default OSC_POSE controller with absolute pose targets
(control_delta=False), matching the low_dim_abs checkpoints."""
import numpy as np
import robomimic.utils.env_utils as EnvUtils
import robomimic.utils.obs_utils as ObsUtils
from robosuite.controllers import load_controller_config
from scipy.spatial.transform import Rotation

OBS_KEYS = ["object", "robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos"]


def env_meta(env_name="PickPlaceCan"):
    ctrl = load_controller_config(default_controller="OSC_POSE")
    ctrl["control_delta"] = False
    return {"env_name": env_name, "type": 1, "env_kwargs": {
        "has_renderer": False, "has_offscreen_renderer": False, "ignore_done": True,
        "use_object_obs": True, "use_camera_obs": False, "control_freq": 20,
        "controller_configs": ctrl, "robots": ["Panda"], "camera_depths": False,
        "camera_heights": 84, "camera_widths": 84, "reward_shaping": False}}


class CanEnv:
    """Minimal single-env wrapper: seed-controlled reset, 10-D action (pos, rot6d, gripper) in, 23-D obs out."""

    def __init__(self):
        ObsUtils.initialize_obs_modality_mapping_from_dict({"low_dim": OBS_KEYS})
        self.env = EnvUtils.create_env_from_metadata(env_meta=env_meta(), render=False,
                                                     render_offscreen=False, use_image_obs=False)

    def obs(self):
        o = self.env.get_observation()
        return np.concatenate([o[k] for k in OBS_KEYS]).astype(np.float32)

    def reset(self, seed):
        np.random.seed(seed)
        self.env.reset()
        return self.obs()

    def step(self, a10):
        a7 = np.concatenate([a10[:3], rot6d_to_axis_angle(a10[3:9]), a10[9:]])
        _, r, _, _ = self.env.step(a7)
        return self.obs(), float(self.env.is_success()["task"])


def rot6d_to_axis_angle(d6):
    """pytorch3d convention: the 6-D vector holds the first two ROWS of the rotation matrix."""
    a1, a2 = np.asarray(d6[:3], float), np.asarray(d6[3:6], float)
    b1 = a1 / np.linalg.norm(a1)
    b2 = a2 - (b1 @ a2) * b1
    b2 /= np.linalg.norm(b2)
    m = np.stack([b1, b2, np.cross(b1, b2)])
    return Rotation.from_matrix(m).as_rotvec()


def axis_angle_to_rot6d(aa):
    return Rotation.from_rotvec(aa).as_matrix()[:2, :].reshape(6)
