"""
Robomimic environment wrappers for low-dim state observations.

Ported from DPPO and DSRL reference implementations:
- RobomimicLowdimWrapper: from dppo/env/gym_utils/wrapper/robomimic_lowdim.py
- ObservationWrapperRobomimic: from dsrl/env_utils.py
- make_robomimic_env: from dsrl/env_utils.py

These use old gym.Env API (not gymnasium) because robomimic uses the old API.
"""

import json
import numpy as np
import gym
from gym import spaces


class RobomimicLowdimWrapper(gym.Env):
    """Wraps a raw robomimic env to extract low-dim observations as Dict{"state": flat_array}.

    - Normalizes obs to [-1, 1] using normalization.npz
    - Unnormalizes actions from [-1, 1] back to raw
    - Returns done=False always (robomimic handles episode length externally)
    """

    def __init__(
        self,
        env,
        normalization_path=None,
        low_dim_keys=None,
        clamp_obs=False,
        init_state=None,
        render_hw=(256, 256),
        render_camera_name="agentview",
    ):
        if low_dim_keys is None:
            low_dim_keys = [
                "robot0_eef_pos",
                "robot0_eef_quat",
                "robot0_gripper_qpos",
                "object",
            ]
        self.env = env
        self.init_state = init_state
        self.render_hw = render_hw
        self.render_camera_name = render_camera_name
        self.clamp_obs = clamp_obs

        # Set up normalization
        self.normalize = normalization_path is not None
        if self.normalize:
            normalization = np.load(normalization_path)
            self.obs_min = normalization["obs_min"]
            self.obs_max = normalization["obs_max"]
            self.action_min = normalization["action_min"]
            self.action_max = normalization["action_max"]

        # Setup spaces
        low = np.full(env.action_dimension, fill_value=-1)
        high = np.full(env.action_dimension, fill_value=1)
        self.action_space = gym.spaces.Box(
            low=low,
            high=high,
            shape=low.shape,
            dtype=low.dtype,
        )
        self.obs_keys = low_dim_keys
        self.observation_space = spaces.Dict()
        obs_example_full = self.env.get_observation()
        obs_example = np.concatenate(
            [obs_example_full[key] for key in self.obs_keys], axis=0
        )
        low = np.full_like(obs_example, fill_value=-1)
        high = np.full_like(obs_example, fill_value=1)
        self.observation_space["state"] = spaces.Box(
            low=low,
            high=high,
            shape=low.shape,
            dtype=np.float32,
        )

    def normalize_obs(self, obs):
        obs = 2 * (
            (obs - self.obs_min) / (self.obs_max - self.obs_min + 1e-6) - 0.5
        )  # -> [-1, 1]
        if self.clamp_obs:
            obs = np.clip(obs, -1, 1)
        return obs

    def unnormalize_action(self, action):
        action = (action + 1) / 2  # [-1, 1] -> [0, 1]
        return action * (self.action_max - self.action_min) + self.action_min

    def get_observation(self, raw_obs):
        obs = {"state": np.concatenate([raw_obs[key] for key in self.obs_keys], axis=0)}
        if self.normalize:
            obs["state"] = self.normalize_obs(obs["state"])
        return obs

    def seed(self, seed=None):
        if seed is not None:
            np.random.seed(seed=seed)
        else:
            np.random.seed()

    def reset(self, options={}, **kwargs):
        if self.init_state is not None:
            raw_obs = self.env.reset_to({"states": self.init_state})
        else:
            new_seed = options.get("seed", None)
            if new_seed is not None:
                self.seed(seed=new_seed)
            raw_obs = self.env.reset()
        return self.get_observation(raw_obs)

    def step(self, action):
        if self.normalize:
            action = self.unnormalize_action(action)
        raw_obs, reward, done, info = self.env.step(action)
        obs = self.get_observation(raw_obs)
        return obs, reward, False, info

    def render(self, mode="rgb_array"):
        h, w = self.render_hw
        return self.env.render(
            mode=mode,
            height=h,
            width=w,
            camera_name=self.render_camera_name,
        )


class ObservationWrapperRobomimic(gym.Env):
    """Flattens Dict{"state": array} -> flat array and applies reward offset.

    For lift: reward_offset=1, so success reward becomes 0, fail becomes -1.
    """

    def __init__(self, env, reward_offset=1):
        self.env = env
        self.action_space = env.action_space
        self.observation_space = env.observation_space
        self.reward_offset = reward_offset

    def seed(self, seed=None):
        if seed is not None:
            np.random.seed(seed=seed)
        else:
            np.random.seed()

    def reset(self, **kwargs):
        options = kwargs.get("options", {})
        new_seed = options.get("seed", None)
        if new_seed is not None:
            self.seed(seed=new_seed)
        raw_obs = self.env.reset()
        obs = raw_obs['state'].flatten()
        return obs

    def step(self, action):
        raw_obs, reward, done, info = self.env.step(action)
        reward = reward - self.reward_offset
        obs = raw_obs['state'].flatten()
        return obs, reward, done, info

    def render(self, **kwargs):
        return self.env.render()


def make_robomimic_env(env='lift', normalization_path=None, low_dim_keys=None,
                       env_meta_path=None):
    """Create a robomimic env with low-dim wrapper.

    Args:
        env: environment name (e.g., 'lift', 'can', 'square')
        normalization_path: path to normalization.npz
        low_dim_keys: list of observation keys to extract
        env_meta_path: path to env metadata JSON file
    """
    import robomimic.utils.env_utils as EnvUtils
    import robomimic.utils.obs_utils as ObsUtils

    if low_dim_keys is None:
        low_dim_keys = [
            "robot0_eef_pos",
            "robot0_eef_quat",
            "robot0_gripper_qpos",
            "object",
        ]

    # Initialize observation modality mapping
    obs_modality_dict = {
        "low_dim": low_dim_keys,
    }
    ObsUtils.initialize_obs_modality_mapping_from_dict(obs_modality_dict)

    # Load env metadata
    with open(env_meta_path, "r") as f:
        env_meta = json.load(f)
    env_meta["reward_shaping"] = False

    # Create robomimic environment
    rm_env = EnvUtils.create_env_from_metadata(
        env_meta=env_meta,
        render=False,
        render_offscreen=False,
        use_image_obs=False,
    )
    rm_env.env.hard_reset = False

    # Wrap with low-dim wrapper
    wrapped = RobomimicLowdimWrapper(
        rm_env,
        normalization_path=normalization_path,
        low_dim_keys=low_dim_keys,
    )
    return wrapped
