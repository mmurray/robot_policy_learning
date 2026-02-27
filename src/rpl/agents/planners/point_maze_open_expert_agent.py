import numpy as np
import torch
from rpl.agents.base_agent import BaseAgent

class PointMazeOpenExpertPlannerAgent(BaseAgent):
    """
    An expert agent for the PointMazeEnv that simulates a rollout over `horizon_steps`,
    applying forces that steer the agent toward the goal.
    """

    def __init__(self, env, agent_name, version, horizon_steps=1, dt=0.01):
        super().__init__(env, agent_name, version)
        self.horizon_steps = horizon_steps
        self.dt = dt  # time step used in simple physics

    def act(self, observation, eval_mode=False):
        state = observation['state']
        if isinstance(state, torch.Tensor):
            state = state.cpu().numpy()

        # Start from last observed timestep
        current = state[:, -1]  # (B, 6)
        agent_pos = current[:, 0:2]  # (B, 2)
        agent_vel = current[:, 2:4]  # (B, 2)
        goal_pos = current[:, 4:6]   # (B, 2)

        B = agent_pos.shape[0]
        actions = []

        for _ in range(self.horizon_steps):
            direction = goal_pos - agent_pos
            norm = np.linalg.norm(direction, axis=-1, keepdims=True)
            direction = np.where(norm > 1e-6, direction / norm, np.zeros_like(direction))

            desired_velocity = direction * 5.0
            force = np.clip(desired_velocity - agent_vel, -1.0, 1.0)  # (B, 2)
            actions.append(force)

            # simulate forward
            agent_vel += force * self.dt
            agent_pos += agent_vel * self.dt

        # Stack into shape (B, C, 2)
        actions = np.stack(actions, axis=1)
        return {'actions': actions}

    def reset(self, obs):
        pass
