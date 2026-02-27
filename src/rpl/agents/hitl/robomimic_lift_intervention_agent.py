"""
Synthetic intervention agent for robomimic Lift.

Runs a learned policy and monitors gripper-to-cube distance.
When the distance exceeds a threshold (after a warmup period),
the expert takes over for the remainder of the episode —
simulating a human supervisor intervening.
"""

import numpy as np
import torch
from rpl.agents.learned_agent import LearnedAgent


class RobomimicLiftInterventionAgent(LearnedAgent):
    """Learned policy + heuristic expert with distance-based takeover.

    During ``eval_mode`` the learned policy runs without monitoring.
    During training, the agent monitors gripper-to-cube distance
    (un-normalized to meters).  After ``warmup_steps``, if the distance
    exceeds ``takeover_threshold`` the expert takes over permanently
    for the rest of the episode.

    Parameters
    ----------
    expert_agent : RobomimicLiftExpertAgent
        Heuristic expert instantiated with the same normalization.
    normalization_path : str
        Path to ``normalization.npz`` for un-normalizing observations.
    takeover_threshold : float
        Gripper-to-cube distance (meters) above which we intervene.
    warmup_steps : int
        Steps at the start of each episode where no intervention check
        is performed (the gripper naturally starts far from the cube).
    intervention_rate : float
        Fraction of environments eligible for intervention (0–1).
    reward_intervention : float
        Immediate reward applied on the takeover step (often 0 or negative).
    """

    # Observation indices for the default Lift low_dim_keys:
    # ['robot0_eef_pos', 'robot0_eef_quat', 'robot0_gripper_qpos', 'object']
    _GRIP_TO_CUBE = slice(16, 19)

    def __init__(
        self,
        expert_agent,
        normalization_path,
        takeover_threshold=0.05,
        warmup_steps=20,
        intervention_rate=1.0,
        reward_intervention=0.0,
        # LearnedAgent params
        env=None,
        agent_name=None,
        version=None,
        model=None,
        device="cuda:0",
        deterministic=False,
        **kwargs,
    ):
        super().__init__(
            env=env,
            agent_name=agent_name,
            version=version,
            model=model,
            device=device,
            deterministic=deterministic,
        )
        self.expert_agent = expert_agent
        self.takeover_threshold = takeover_threshold
        self.warmup_steps = warmup_steps
        self.intervention_rate = intervention_rate
        self.reward_intervention = reward_intervention

        # Load obs normalization for computing metric in meters
        norm = np.load(normalization_path)
        self.obs_min = norm["obs_min"].astype(np.float64)
        self.obs_max = norm["obs_max"].astype(np.float64)

        # Per-environment episode state (set in reset)
        self._intervening = None       # (B,) bool
        self._allow_intervention = None  # (B,) bool
        self._step = None              # (B,) int

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _unnormalize_obs(self, obs):
        """[-1, 1] → raw."""
        return (obs + 1) / 2 * (self.obs_max - self.obs_min + 1e-6) + self.obs_min

    def _gripper_cube_distance(self, state_2d):
        """Compute gripper-to-cube distance in meters.

        Args:
            state_2d: (B, obs_dim) normalized observation (last timestep).
        Returns:
            (B,) distance in meters.
        """
        raw = self._unnormalize_obs(state_2d)
        grip_to_cube = raw[:, self._GRIP_TO_CUBE]  # (B, 3)
        return np.linalg.norm(grip_to_cube, axis=1)

    # ------------------------------------------------------------------
    # BaseAgent interface
    # ------------------------------------------------------------------

    def reset(self, observation):
        state = observation["state"]
        if isinstance(state, torch.Tensor):
            state = state.cpu().numpy()
        if state.ndim == 3:
            state = state[:, -1]
        B = state.shape[0]

        self._intervening = np.zeros(B, dtype=bool)
        self._step = np.zeros(B, dtype=int)

        # Decide which envs are eligible for intervention this episode
        if B == 1:
            self._allow_intervention = np.random.random(1) < self.intervention_rate
        else:
            n_allowed = int(np.round(self.intervention_rate * B))
            mask = np.zeros(B, dtype=bool)
            mask[:n_allowed] = True
            np.random.shuffle(mask)
            self._allow_intervention = mask

        # Reset the expert's per-env phase tracking
        self.expert_agent.reset(observation)

    def act(self, observation, eval_mode=False, **kwargs):
        state = observation["state"]
        if isinstance(state, torch.Tensor):
            state_np = state.cpu().numpy()
        else:
            state_np = np.asarray(state)
        # Flatten time dim for metric computation
        state_2d = state_np[:, -1] if state_np.ndim == 3 else state_np

        B = state_2d.shape[0]
        self._step += 1

        # ---- learned policy action ----
        obs_tensor = self.preprocess_observation(observation)
        with torch.no_grad():
            learned_sample = self.model(
                obs_tensor,
                deterministic=self.deterministic or eval_mode,
                **kwargs,
            )
        learned_actions = self.postprocess_action(learned_sample)  # (B, T, D)

        if eval_mode:
            return {
                "actions": learned_actions,
                "interventions": np.zeros(B, dtype=np.float32),
                "takeovers": np.zeros(B, dtype=np.float32),
                "rewards": np.zeros(B, dtype=np.float32),
            }

        # ---- expert action ----
        expert_result = self.expert_agent.act(observation)
        expert_actions = expert_result["actions"]  # (B, D)
        # Expand to match learned shape: (B, D) → (B, T, D)
        if expert_actions.ndim == 2 and learned_actions.ndim == 3:
            T = learned_actions.shape[1]
            expert_actions = np.repeat(
                expert_actions[:, np.newaxis, :], T, axis=1
            )

        # ---- deviation check ----
        dist = self._gripper_cube_distance(state_2d)
        new_takeover = (
            ~self._intervening
            & self._allow_intervention
            & (self._step >= self.warmup_steps)
            & (dist > self.takeover_threshold)
        )

        prev_intervening = self._intervening.copy()
        self._intervening |= new_takeover  # permanent for episode
        takeovers = (new_takeover).astype(np.float32)

        # ---- select action ----
        if learned_actions.ndim == 3:
            mask = self._intervening[:, None, None].astype(np.float32)
        else:
            mask = self._intervening[:, None].astype(np.float32)
        actions = expert_actions * mask + learned_actions * (1 - mask)

        # ---- reward signal ----
        rewards = np.zeros(B, dtype=np.float32)
        rewards[new_takeover] = self.reward_intervention

        return {
            "actions": actions,
            "interventions": self._intervening.astype(np.float32),
            "takeovers": takeovers,
            "rewards": rewards,
        }
