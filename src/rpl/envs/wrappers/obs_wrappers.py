import gymnasium as gym
from gymnasium import ObservationWrapper
from gymnasium.spaces import Dict as DictSpace, Box
import numpy as np


class ObservationProcessorWrapper(ObservationWrapper):
    def __init__(self, env, obs_processor_dict, obs_space_override_dict=None, env_name=""):
        """
        Args:
            env (gym.Env): The wrapped environment.
            obs_processor_dict (dict): Mapping of observation keys to processor instances
                                       with a .process() method.
            obs_space_override_dict (dict, optional): Mapping of keys to new gym.Space objects
                                                      if the processor changes the output shape/type.
        """
        super().__init__(env)
        # assert isinstance(env.observation_space, DictSpace), \
        #     "ObservationProcessorWrapper requires a Dict observation space"

        self.obs_processor_dict = obs_processor_dict
        self.obs_space_override_dict = obs_space_override_dict or {}

        # self.observation_space = self._get_transformed_observation_space()
        self.env_name = env_name

    def observation(self, observation):
        processed_obs = {}
        for key, value in observation.items():
            if key in self.obs_processor_dict:
                processed_obs[key] = self.obs_processor_dict[key].process(value)
            else:
                processed_obs[key] = value
        return processed_obs

    def _get_transformed_observation_space(self):
        original_space = self.env.observation_space.spaces
        new_space = {}

        for key in original_space:
            if key in self.obs_space_override_dict:
                new_space[key] = self.obs_space_override_dict[key]
            else:
                new_space[key] = original_space[key]

        return DictSpace(new_space)


class CombineObsKeysWrapper(ObservationWrapper):
    def __init__(self, env, key1="state", key2="desired_goal", new_key="state", env_name=""):
        super().__init__(env)
        assert isinstance(env.observation_space, DictSpace), "Env must use Dict observation space"

        self.key1 = key1
        self.key2 = key2
        self.new_key = new_key

        space1 = env.observation_space[self.key1]
        space2 = env.observation_space[self.key2]
        assert isinstance(space1, Box) and isinstance(space2, Box), "Keys must be Box spaces"

        low = np.concatenate([space1.low, space2.low], axis=-1)
        high = np.concatenate([space1.high, space2.high], axis=-1)

        self.observation_space = gym.spaces.Dict({
            self.new_key: Box(low=low, high=high, dtype=np.float32)
        })
        self.env_name = env_name

    def observation(self, obs):
        combined = np.concatenate([obs[self.key1], obs[self.key2]], axis=-1)
        return {self.new_key: combined}
