import numpy as np

from rpl.agents.base_agent import BaseAgent

class RandomAgent(BaseAgent):
    """An agent that selects random actions from the environment's action space."""

    def __init__(self, env, **kwargs):
        super().__init__(env, **kwargs)

    def act(self, observation, eval_mode=False):
        first_val = next(iter(observation.values()))
        B = first_val.shape[0] if hasattr(first_val, 'shape') and first_val.ndim >= 2 else 1
        actions = np.stack([self.env.action_space.sample() for _ in range(B)])
        return {'actions': actions}

    def reset(self, observation):
        pass
