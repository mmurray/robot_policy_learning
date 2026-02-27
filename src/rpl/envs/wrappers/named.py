import gymnasium as gym


class NamedEnv(gym.Wrapper):

    def __init__(
        self,
        env,
        env_name,
        **kwargs,
    ):
        super().__init__(env)
        self.env_name = env_name