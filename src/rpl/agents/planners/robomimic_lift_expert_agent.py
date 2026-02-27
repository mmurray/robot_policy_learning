"""
Heuristic expert agent for the robomimic Lift task.

Uses proportional control to reach, grasp, and lift a cube.

Observation layout (low_dim_keys=['robot0_eef_pos', 'robot0_eef_quat',
                                   'robot0_gripper_qpos', 'object']):
    indices 0-2:   robot0_eef_pos (3D)
    indices 3-6:   robot0_eef_quat (4D)
    indices 7-8:   robot0_gripper_qpos (2D)
    indices 9-11:  cube_pos (3D)
    indices 12-15: cube_quat (4D)
    indices 16-18: gripper_to_cube_pos (3D)

Action layout (OSC_POSE, 7D):
    [dx, dy, dz, wx, wy, wz, gripper]
    Actions are in [-1, 1].  The OSC_POSE controller maps these
    internally to position deltas (±0.05 m) and rotation deltas
    (±0.5 rad).  Gripper: +1 = close, -1 = open.
"""

import numpy as np
from rpl.agents.base_agent import BaseAgent


class RobomimicLiftExpertAgent(BaseAgent):
    """Heuristic expert for robomimic Lift.

    If *normalization_path* is provided, incoming observations are
    un-normalized from [-1, 1] to raw so that the proportional
    controller can reason in metric space.  Actions are always
    output in [-1, 1] (the OSC_POSE controller's input range).

    Parameters
    ----------
    normalization_path : str or None
        Path to ``normalization.npz`` (keys: obs_min, obs_max).
    reach_height_offset : float
        Height above cube to aim for during the approach phase (meters).
    grasp_xy_threshold : float
        XY distance threshold to transition from reach to lower (meters).
    grasp_z_threshold : float
        Z distance from cube center to begin closing the gripper (meters).
    lift_height : float
        Absolute z target for the lift phase (meters).
    position_gain : float
        Proportional gain mapping position error (meters) to [-1, 1]
        controller input.  gain=20 means 5 cm error → full speed (1.0).
    grasp_steps : int
        Number of steps to hold the gripper closed before lifting.
    """

    # Observation indices (for the default low_dim_keys order)
    _EEF_POS = slice(0, 3)
    _EEF_QUAT = slice(3, 7)
    _GRIPPER_QPOS = slice(7, 9)
    _CUBE_POS = slice(9, 12)
    _CUBE_QUAT = slice(12, 16)
    _GRIP_TO_CUBE = slice(16, 19)

    def __init__(
        self,
        normalization_path=None,
        reach_height_offset=0.06,
        grasp_xy_threshold=0.02,
        grasp_z_threshold=0.02,
        lift_height=0.95,
        position_gain=20.0,
        grasp_steps=15,
        **kwargs,
    ):
        super().__init__(**kwargs)

        self.reach_height_offset = reach_height_offset
        self.grasp_xy_threshold = grasp_xy_threshold
        self.grasp_z_threshold = grasp_z_threshold
        self.lift_height = lift_height
        self.position_gain = position_gain
        self.grasp_steps = grasp_steps

        # Normalization (obs only — actions are output in [-1, 1] directly)
        self.normalize = normalization_path is not None
        if self.normalize:
            norm = np.load(normalization_path)
            self.obs_min = norm["obs_min"].astype(np.float64)
            self.obs_max = norm["obs_max"].astype(np.float64)

        # Per-environment state
        self._phase = None          # 0=reach, 1=lower, 2=grasp, 3=lift
        self._grasp_counter = None  # counts steps spent in grasp phase

    # ------------------------------------------------------------------
    # Normalization helpers
    # ------------------------------------------------------------------
    def _unnormalize_obs(self, obs):
        """[-1, 1] → raw."""
        return (obs + 1) / 2 * (self.obs_max - self.obs_min + 1e-6) + self.obs_min

    # ------------------------------------------------------------------
    # BaseAgent interface
    # ------------------------------------------------------------------
    def reset(self, observation):
        state = np.asarray(observation["state"])
        if state.ndim == 1:
            state = state[np.newaxis]
        if state.ndim == 3:
            state = state[:, -1]
        B = state.shape[0]
        self._phase = np.zeros(B, dtype=int)
        self._grasp_counter = np.zeros(B, dtype=int)

    def act(self, observation, eval_mode=False):
        state = np.asarray(observation["state"])
        if state.ndim == 1:
            state = state[np.newaxis]
        if state.ndim == 3:
            state = state[:, -1]

        if self.normalize:
            state = self._unnormalize_obs(state)

        B = state.shape[0]
        if self._phase is None or self._phase.shape[0] != B:
            self._phase = np.zeros(B, dtype=int)
            self._grasp_counter = np.zeros(B, dtype=int)

        eef_pos = state[:, self._EEF_POS]       # (B, 3)
        cube_pos = state[:, self._CUBE_POS]      # (B, 3)

        # Output actions in controller input space [-1, 1]
        actions = np.zeros((B, 7), dtype=np.float64)

        for phase_id in range(4):
            mask = self._phase == phase_id
            if not np.any(mask):
                continue

            eef = eef_pos[mask]
            cube = cube_pos[mask]
            idx = np.where(mask)[0]

            if phase_id == 0:
                # REACH: move above cube, gripper open
                target = cube.copy()
                target[:, 2] += self.reach_height_offset
                actions[mask, :3] = (target - eef) * self.position_gain
                actions[mask, 6] = -1.0  # open

                # Transition when XY close enough
                xy_dist = np.linalg.norm(eef[:, :2] - cube[:, :2], axis=1)
                self._phase[idx[xy_dist < self.grasp_xy_threshold]] = 1

            elif phase_id == 1:
                # LOWER: descend to cube, gripper open
                target = cube.copy()
                actions[mask, :3] = (target - eef) * self.position_gain
                actions[mask, 6] = -1.0  # open

                # Transition when Z close enough
                z_dist = np.abs(eef[:, 2] - cube[:, 2])
                self._phase[idx[z_dist < self.grasp_z_threshold]] = 2

            elif phase_id == 2:
                # GRASP: hold position on cube, close gripper
                target = cube.copy()
                actions[mask, :3] = (target - eef) * self.position_gain
                actions[mask, 6] = 1.0  # close

                # Count grasp steps and advance after enough time
                self._grasp_counter[idx] += 1
                self._phase[idx[self._grasp_counter[idx] >= self.grasp_steps]] = 3

            elif phase_id == 3:
                # LIFT: move straight up, keep gripper closed
                target = eef.copy()
                target[:, 2] = self.lift_height
                actions[mask, :3] = (target - eef) * self.position_gain
                actions[mask, 6] = 1.0  # close

        # Clip to [-1, 1] (controller input range)
        actions[:, :3] = np.clip(actions[:, :3], -1.0, 1.0)
        actions[:, 3:6] = 0.0  # no rotation
        actions[:, 6] = np.clip(actions[:, 6], -1.0, 1.0)

        return {"actions": actions.astype(np.float32)}
