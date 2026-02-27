"""
Environment wrappers for DSRL training with SB3.

FlatDictObsWrapper: Extracts flat obs from Dict observation space.
ActionChunkWrapper: Executes multi-step actions sequentially.

Reference: https://arxiv.org/abs/2410.02169
"""

import numpy as np
import gymnasium
from gymnasium import spaces


class FlatDictObsWrapper(gymnasium.ObservationWrapper):
    """Extracts a single key from a Dict observation, returning a flat array.

    Bridges between our Dict-obs environments (CombineObsKeysWrapper)
    and SB3's flat observation requirement.
    """

    def __init__(self, env, key="state"):
        super().__init__(env)
        self.key = key
        assert isinstance(env.observation_space, spaces.Dict), \
            f"Expected Dict observation space, got {type(env.observation_space)}"
        self.observation_space = env.observation_space[key]

    def observation(self, obs):
        return obs[self.key]


class ActionChunkWrapper(gymnasium.Env):
    """Executes multi-step actions in an environment.

    Takes a flat action vector (act_steps * action_dim,) or a 2D array
    (act_steps, action_dim), and steps through each sub-action sequentially.
    Returns the final observation and summed reward.

    Handles both old gym (4-tuple step, single-value reset) and new gymnasium
    (5-tuple step, 2-tuple reset) inner environments, always outputting
    gymnasium-style 5-tuple step and 2-tuple reset.

    Based on the DSRL reference implementation.
    """

    def __init__(self, env, act_steps, obs_dim, max_episode_steps):
        super().__init__()
        self.env = env
        self.act_steps = act_steps
        self.max_episode_steps = max_episode_steps

        # Detect if inner env uses old gym API (gym.Env) vs gymnasium.Env
        import gym as old_gym
        self._old_gym = isinstance(env, old_gym.Env) and not isinstance(env, gymnasium.Env)

        # Flat action space: (act_steps * action_dim,)
        base_low = env.action_space.low
        base_high = env.action_space.high
        self.action_space = spaces.Box(
            low=np.tile(base_low, act_steps),
            high=np.tile(base_high, act_steps),
            dtype=np.float32,
        )
        self.observation_space = spaces.Box(
            low=-np.inf * np.ones(obs_dim),
            high=np.inf * np.ones(obs_dim),
            dtype=np.float32,
        )
        self.count = 0

    def reset(self, seed=None, **kwargs):
        if self._old_gym:
            obs = self.env.reset()
            info = {}
        else:
            obs, info = self.env.reset(seed=seed, **kwargs)
        self.count = 0
        return obs, info

    def step(self, action):
        if len(action.shape) == 1:
            action = action.reshape(self.act_steps, -1)

        reward_total = 0
        done = False
        info = {}

        for i in range(action.shape[0]):
            self.count += 1

            if self._old_gym:
                obs, reward, done_i, info = self.env.step(action[i])
                done = bool(done_i)
            else:
                obs, reward, terminated, truncated, info = self.env.step(action[i])
                done = terminated or truncated

            reward_total += reward

            if self.count >= self.max_episode_steps:
                done = True

            if done:
                info['terminal_observation'] = obs
                break

        # Always return gymnasium 5-tuple
        return obs, reward_total, done, False, info

    def render(self):
        return self.env.render()

    def close(self):
        return self.env.close()
