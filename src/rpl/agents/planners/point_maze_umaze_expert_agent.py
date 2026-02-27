import numpy as np
import torch
from rpl.agents.base_agent import BaseAgent

class PointMazeUMazeExpertAgent(BaseAgent):
    """
    Expert agent for U-Maze that follows a hardcoded path of waypoints from start to goal.
    Only supports B=1 (single environment) due to scalar waypoint tracking.
    """

    def __init__(self, env, agent_name, version):
        super().__init__(env, agent_name, version)
        # These are approximate waypoints for the U-Maze layout
        self.waypoints = np.array([
            [0.0, 0.0],    # start
            [6.2, 0.0],
            [0.5, 0.6],
            [0.5, -0.6],
            [1.0, -0.6],   # exit turn
            [1.0, 0.0]     # goal vicinity
        ])
        self.current_waypoint_idx = None

    def reset(self, obs):
        self.current_waypoint_idx = 0

    def act(self, observation, eval_mode=False):
        if isinstance(observation['observation'], torch.Tensor):
            obs_np = observation['observation'].cpu().numpy()
        else:
            obs_np = observation['observation']

        # Ensure batched: (B, D) or (B, T, D)
        if obs_np.ndim == 1:
            obs_np = obs_np[np.newaxis]  # (1, D)

        # If multi-step (B, T, D), take last timestep
        if obs_np.ndim == 3:
            obs_np = obs_np[:, -1, :]  # (B, D)

        assert obs_np.shape[0] == 1, "PointMazeUMazeExpertAgent only supports B=1"

        pos = obs_np[..., :2]   # (1, 2)
        vel = obs_np[..., 2:4]  # (1, 2)

        # Initialize waypoint index if unset
        if self.current_waypoint_idx is None:
            self.current_waypoint_idx = 0

        # Current target
        target = self.waypoints[self.current_waypoint_idx]

        # Advance to next waypoint if close
        while self.current_waypoint_idx < len(self.waypoints) - 1:
            dist = np.linalg.norm(pos - target, axis=-1)
            if dist < 0.1:
                self.current_waypoint_idx += 1
                target = self.waypoints[self.current_waypoint_idx]
            else:
                break

        # Compute direction and velocity
        direction = target - pos
        norm = np.linalg.norm(direction, axis=-1, keepdims=True)
        direction = np.where(norm > 1e-6, direction / norm, np.zeros_like(direction))
        desired_velocity = direction * 5.0

        force = desired_velocity - vel
        force = np.clip(force, -1.0, 1.0)  # (1, 2)

        return {'actions': force}
