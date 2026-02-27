import numpy as np
from rpl.agents.base_agent import BaseAgent

class FetchReachExpertAgent(BaseAgent):
    """
    An expert agent for the FetchReachEnv.

    Expects observation dict with 'state' key containing concatenated
    [observation (10d), desired_goal (3d)] = 13d vector.
    The first 3 dims of observation are end-effector position,
    and desired_goal is the target position.
    """

    def act(self, observation, eval_mode=False):
        state = np.asarray(observation["state"])
        if state.ndim == 1:
            state = state[np.newaxis]  # (1, 13)
        ee_position = state[:, :3]       # (B, 3)
        goal_position = state[:, 10:13]  # (B, 3)

        # Simple proportional control
        action_3d = np.clip((goal_position - ee_position) * 10.0, -1.0, 1.0)

        # FetchReach actions have 4 dimensions: [dx, dy, dz, gripper_open/close]
        gripper = np.zeros((state.shape[0], 1))
        actions = np.concatenate([action_3d, gripper], axis=-1)  # (B, 4)
        return {'actions': actions}

    def reset(self, observation):
        pass
