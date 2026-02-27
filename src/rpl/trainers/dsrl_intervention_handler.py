"""
Intervention handler for DSRL training.

Manages intervention detection and expert data injection during
DSRL rollout collection.  Supports three modes:

- ``direct_action``: Expert actions stored directly in replay buffer
  (DSRL-NA only).
- ``direct_action_plus_noise``: Expert actions in buffer + inverse-mapped
  noise for the noise critic (DSRL-NA only).
- ``inverse_noise``: Expert actions inverse-mapped to noise space and
  stored as noise in the buffer (DSRL-SAC or DSRL-NA).
"""

import logging
from collections import namedtuple
import numpy as np
import torch

log = logging.getLogger(__name__)


# Match SB3's ReplayBufferSamples format for compatibility with critic training
ExpertBufferSamples = namedtuple(
    "ExpertBufferSamples",
    ["observations", "actions", "next_observations", "dones", "rewards"],
)


class ExpertTransitionBuffer:
    """Ring buffer storing (obs, action, reward, next_obs, done) for expert transitions.

    Stores numpy arrays on CPU and returns torch tensors on sample().
    Uses SB3-compatible named tuple format for direct use with critic training code.
    """

    def __init__(self, max_size=10000):
        self.max_size = max_size
        self._obs = None
        self._actions = None
        self._rewards = None
        self._next_obs = None
        self._dones = None
        self._size = 0
        self._write_idx = 0

    def add(self, obs, actions, rewards, next_obs, dones):
        """Add a batch of transitions.

        Parameters
        ----------
        obs : np.ndarray (n, obs_dim)
        actions : np.ndarray (n, action_dim)
        rewards : np.ndarray (n,)
        next_obs : np.ndarray (n, obs_dim)
        dones : np.ndarray (n,) bool
        """
        n = obs.shape[0]
        if n == 0:
            return

        # Lazy init on first add
        if self._obs is None:
            obs_dim = obs.shape[1]
            act_dim = actions.shape[1]
            self._obs = np.zeros((self.max_size, obs_dim), dtype=np.float32)
            self._actions = np.zeros((self.max_size, act_dim), dtype=np.float32)
            self._rewards = np.zeros((self.max_size,), dtype=np.float32)
            self._next_obs = np.zeros((self.max_size, obs_dim), dtype=np.float32)
            self._dones = np.zeros((self.max_size,), dtype=np.float32)

        for i in range(n):
            idx = self._write_idx
            self._obs[idx] = obs[i]
            self._actions[idx] = actions[i]
            self._rewards[idx] = rewards[i]
            self._next_obs[idx] = next_obs[i]
            self._dones[idx] = float(dones[i])
            self._write_idx = (self._write_idx + 1) % self.max_size
            self._size = min(self._size + 1, self.max_size)

    def sample(self, batch_size, device):
        """Sample a batch and return as ExpertBufferSamples (torch tensors).

        Parameters
        ----------
        batch_size : int
        device : torch.device or str

        Returns
        -------
        ExpertBufferSamples
        """
        indices = np.random.randint(0, self._size, size=batch_size)
        return ExpertBufferSamples(
            observations=torch.tensor(self._obs[indices], device=device),
            actions=torch.tensor(self._actions[indices], device=device),
            next_observations=torch.tensor(self._next_obs[indices], device=device),
            dones=torch.tensor(self._dones[indices], device=device).unsqueeze(1),
            rewards=torch.tensor(self._rewards[indices], device=device).unsqueeze(1),
        )

    def __len__(self):
        return self._size


class DSRLInterventionHandler:
    """Orchestrates intervention during DSRL collect_rollouts.

    Parameters
    ----------
    expert_agent : RobomimicLiftExpertAgent
        Heuristic expert for generating corrective actions.
    normalization_path : str
        Path to normalization.npz for distance computation.
    inverse_noise_mapper : InverseNoiseMapper or None
        Mapper for converting actions to noise space.
        Required for 'direct_action_plus_noise' and 'inverse_noise' modes.
    mode : str
        One of 'direct_action', 'direct_action_plus_noise', 'inverse_noise'.
    base_policy : BasePolicyWrapper
        Frozen diffusion policy wrapper (for inverse mapping evaluation).
    act_steps : int
        Number of action steps in the chunk (T).
    action_dim : int
        Dimensionality of each action (D).
    device : str or torch.device
        Device for tensor operations.
    takeover_threshold : float
        Gripper-to-cube distance (meters) above which expert takes over.
    warmup_steps : int
        Steps at episode start before intervention checks begin.
    intervention_rate : float
        Fraction of environments eligible for intervention per episode.
    reward_takeover_penalty : float
        Reward added on the first step of each takeover (typically negative).
    reward_expert_bonus : float
        Reward added on every expert intervention step (typically positive).
    """

    # Observation indices for default Lift low_dim_keys
    _GRIP_TO_CUBE = slice(16, 19)

    def __init__(
        self,
        expert_agent,
        normalization_path,
        inverse_noise_mapper,
        mode,
        base_policy,
        act_steps,
        action_dim,
        device,
        takeover_threshold=0.05,
        warmup_steps=20,
        intervention_rate=1.0,
        reward_takeover_penalty=0.0,
        reward_expert_bonus=0.0,
        expert_noise_buffer_size=5000,
        expert_transition_buffer_size=10000,
    ):
        assert mode in ('direct_action', 'direct_action_plus_noise', 'inverse_noise'), \
            f"Unknown intervention mode: {mode}"

        self.expert_agent = expert_agent
        self.mapper = inverse_noise_mapper
        self.mode = mode
        self.base_policy = base_policy
        self.act_steps = act_steps
        self.action_dim = action_dim
        self.device = device
        self.takeover_threshold = takeover_threshold
        self.warmup_steps = warmup_steps
        self.intervention_rate = intervention_rate
        self.reward_takeover_penalty = reward_takeover_penalty
        self.reward_expert_bonus = reward_expert_bonus

        # Load normalization for un-normalizing obs to compute distance
        norm = np.load(normalization_path)
        self.obs_min = norm["obs_min"].astype(np.float64)
        self.obs_max = norm["obs_max"].astype(np.float64)

        # Per-env episode state
        self._intervening = None       # (n_envs,) bool
        self._allow_intervention = None  # (n_envs,) bool
        self._step = None              # (n_envs,) int

        # Expert noise ring buffer for direct_action_plus_noise mode
        # Stores (obs_tensor, noise_tensor) pairs on CPU
        self._expert_noise_buffer_size = expert_noise_buffer_size
        self._expert_noise_buffer = []  # list of (obs, noise) tensor pairs
        self._expert_noise_write_idx = 0

        # Expert transition buffer for separate critic training
        self.expert_transition_buffer = ExpertTransitionBuffer(
            max_size=expert_transition_buffer_size
        )

        # Logging counters
        self.total_steps = 0
        self.intervention_steps = 0

    # ------------------------------------------------------------------
    # Observation helpers
    # ------------------------------------------------------------------

    def _unnormalize_obs(self, obs):
        """[-1, 1] -> raw metric space."""
        return (obs + 1) / 2 * (self.obs_max - self.obs_min + 1e-6) + self.obs_min

    def _gripper_cube_distance(self, obs_2d):
        """Compute gripper-to-cube distance in meters.

        Args:
            obs_2d: (n_envs, obs_dim) normalized numpy array.
        Returns:
            (n_envs,) distances in meters.
        """
        raw = self._unnormalize_obs(obs_2d)
        grip_to_cube = raw[:, self._GRIP_TO_CUBE]
        return np.linalg.norm(grip_to_cube, axis=1)

    # ------------------------------------------------------------------
    # Episode lifecycle
    # ------------------------------------------------------------------

    def on_episode_reset(self, obs, env_indices=None):
        """Reset intervention state for new/reset episodes.

        Parameters
        ----------
        obs : np.ndarray
            (n_envs, obs_dim) current observations.
        env_indices : array-like or None
            Which env indices were reset.  None means all envs.
        """
        n_envs = obs.shape[0]

        if self._intervening is None or env_indices is None:
            # Full reset
            self._intervening = np.zeros(n_envs, dtype=bool)
            self._step = np.zeros(n_envs, dtype=int)

            if n_envs == 1:
                self._allow_intervention = np.random.random(1) < self.intervention_rate
            else:
                n_allowed = int(np.round(self.intervention_rate * n_envs))
                mask = np.zeros(n_envs, dtype=bool)
                mask[:n_allowed] = True
                np.random.shuffle(mask)
                self._allow_intervention = mask

            # Reset expert agent
            obs_dict = {"state": obs[:, np.newaxis, :]}
            self.expert_agent.reset(obs_dict)
        else:
            # Partial reset: only reset the specified envs
            for idx in env_indices:
                self._intervening[idx] = False
                self._step[idx] = 0
                self._allow_intervention[idx] = np.random.random() < self.intervention_rate

            # Reset expert state only for done envs (not all envs)
            for idx in env_indices:
                self.expert_agent._phase[idx] = 0
                self.expert_agent._grasp_counter[idx] = 0

    # ------------------------------------------------------------------
    # Per-step intervention logic
    # ------------------------------------------------------------------

    def process_step(self, obs, learned_action, learned_buffer_action):
        """Check for intervention and return appropriate env/buffer data.

        Parameters
        ----------
        obs : np.ndarray
            (n_envs, obs_dim) current observations (normalized).
        learned_action : np.ndarray
            (n_envs, act_steps * action_dim) action from the learned policy
            to execute in env.
        learned_buffer_action : np.ndarray
            (n_envs, act_steps * action_dim) action to store in replay buffer
            from the learned policy.  For DSRL-NA this is the diffused action;
            for DSRL-SAC this is the scaled noise.

        Returns
        -------
        action_for_env : np.ndarray
            (n_envs, act_steps * action_dim) action to step in environment.
        buffer_action : np.ndarray
            (n_envs, act_steps * action_dim) action to store in replay buffer.
        is_intervention : np.ndarray
            (n_envs,) bool mask of which envs had expert intervention.
        is_new_takeover : np.ndarray
            (n_envs,) bool mask — True only on the first step of each takeover.
        """
        n_envs = obs.shape[0]
        self._step += 1
        self.total_steps += n_envs

        # Compute distance to check intervention condition
        dist = self._gripper_cube_distance(obs)

        # Determine new takeovers
        new_takeover = (
            ~self._intervening
            & self._allow_intervention
            & (self._step >= self.warmup_steps)
            & (dist > self.takeover_threshold)
        )
        self._intervening |= new_takeover  # permanent for episode

        if not np.any(self._intervening):
            # No interventions active — fast path
            return learned_action, learned_buffer_action, self._intervening.copy(), new_takeover

        # Get expert actions only for intervening envs to avoid
        # advancing the expert's internal state machine (phase,
        # grasp_counter) for non-intervening environments.
        mask = self._intervening

        # Save expert state for non-intervening envs
        saved_phase = self.expert_agent._phase.copy()
        saved_counter = self.expert_agent._grasp_counter.copy()

        obs_dict = {"state": obs[:, np.newaxis, :]}  # (n_envs, 1, obs_dim)
        expert_result = self.expert_agent.act(obs_dict)
        expert_actions_raw = expert_result["actions"]  # (n_envs, action_dim)

        # Restore expert state for non-intervening envs
        non_int_mask = ~mask
        self.expert_agent._phase[non_int_mask] = saved_phase[non_int_mask]
        self.expert_agent._grasp_counter[non_int_mask] = saved_counter[non_int_mask]

        # Expand expert action to match action chunk: (n_envs, D) -> (n_envs, T*D)
        if expert_actions_raw.ndim == 2 and expert_actions_raw.shape[1] == self.action_dim:
            expert_actions_chunked = np.tile(
                expert_actions_raw, (1, self.act_steps)
            )  # Tiles [a1..aD] T times: [a1..aD, a1..aD, ...]
        else:
            expert_actions_chunked = expert_actions_raw.reshape(n_envs, -1)
        int_count = np.sum(mask)
        self.intervention_steps += int_count

        # Action for environment: use expert where intervening
        action_for_env = learned_action.copy()
        action_for_env[mask] = expert_actions_chunked[mask]

        # Buffer action depends on mode
        buffer_action = learned_buffer_action.copy()

        if self.mode == 'direct_action':
            # Store expert actions directly as diffused actions
            buffer_action[mask] = expert_actions_chunked[mask]

        elif self.mode == 'direct_action_plus_noise':
            # Store expert actions as the buffer action
            buffer_action[mask] = expert_actions_chunked[mask]
            # Inverse-map expert actions to noise and store in ring buffer
            # for noise critic distillation
            if int_count > 0 and self.mapper is not None:
                int_obs = torch.tensor(
                    obs[mask], device=self.device, dtype=torch.float32
                )
                int_targets = torch.tensor(
                    expert_actions_chunked[mask].reshape(-1, self.act_steps, self.action_dim),
                    device=self.device, dtype=torch.float32,
                )
                mapped_noise, recon_error = self.mapper.map(int_obs, int_targets)
                if log.isEnabledFor(logging.DEBUG):
                    log.debug(
                        f"Expert noise buffer: {int_count} pairs, "
                        f"mean recon error={recon_error.mean().item():.6f}"
                    )
                # Store each pair in the ring buffer (on CPU to save GPU memory)
                obs_cpu = int_obs.cpu()
                noise_cpu = mapped_noise.cpu()
                for i in range(int_count):
                    pair = (obs_cpu[i], noise_cpu[i])
                    if len(self._expert_noise_buffer) < self._expert_noise_buffer_size:
                        self._expert_noise_buffer.append(pair)
                    else:
                        self._expert_noise_buffer[self._expert_noise_write_idx] = pair
                    self._expert_noise_write_idx = (
                        (self._expert_noise_write_idx + 1) % self._expert_noise_buffer_size
                    )

        elif self.mode == 'inverse_noise':
            # Inverse-map expert actions to noise space
            if int_count > 0 and self.mapper is not None:
                int_obs = torch.tensor(
                    obs[mask], device=self.device, dtype=torch.float32
                )
                int_targets = torch.tensor(
                    expert_actions_chunked[mask].reshape(-1, self.act_steps, self.action_dim),
                    device=self.device, dtype=torch.float32,
                )
                mapped_noise, recon_error = self.mapper.map(int_obs, int_targets)

                if log.isEnabledFor(logging.DEBUG):
                    log.debug(
                        f"Inverse mapping: {int_count} envs, "
                        f"mean recon error={recon_error.mean().item():.6f}"
                    )

                # For DSRL-NA: diffuse the mapped noise to get the buffer action
                # For DSRL-SAC: store the mapped noise directly (scaled)
                mapped_noise_flat = mapped_noise.reshape(-1, self.act_steps * self.action_dim)

                # Diffuse through base policy to get actions
                diffused = self.base_policy(int_obs, mapped_noise, return_numpy=True)
                diffused_flat = diffused.reshape(-1, self.act_steps * self.action_dim)
                buffer_action[mask] = diffused_flat

        return action_for_env, buffer_action, self._intervening.copy(), new_takeover

    def process_step_sac(self, obs, learned_noise_action, learned_buffer_action, scale_action_fn):
        """Check for intervention in DSRL-SAC mode.

        For DSRL-SAC the buffer stores scaled noise, and the
        DiffusionPolicyEnvWrapper converts noise -> actions.

        Parameters
        ----------
        obs : np.ndarray
            (n_envs, obs_dim) current observations (normalized).
        learned_noise_action : np.ndarray
            (n_envs, T*D) noise from SAC policy (unscaled).
        learned_buffer_action : np.ndarray
            (n_envs, T*D) scaled noise for replay buffer.
        scale_action_fn : callable
            SB3 policy.scale_action for converting to buffer format.

        Returns
        -------
        noise_for_env : np.ndarray
            (n_envs, T*D) noise to pass to DiffusionPolicyEnvWrapper.
        buffer_action : np.ndarray
            (n_envs, T*D) scaled noise/mapped noise for replay buffer.
        is_intervention : np.ndarray
            (n_envs,) bool mask.
        is_new_takeover : np.ndarray
            (n_envs,) bool mask — True only on the first step of each takeover.
        """
        n_envs = obs.shape[0]
        self._step += 1
        self.total_steps += n_envs

        dist = self._gripper_cube_distance(obs)
        new_takeover = (
            ~self._intervening
            & self._allow_intervention
            & (self._step >= self.warmup_steps)
            & (dist > self.takeover_threshold)
        )
        self._intervening |= new_takeover

        if not np.any(self._intervening):
            return learned_noise_action, learned_buffer_action, self._intervening.copy(), new_takeover

        mask = self._intervening

        # Save/restore expert state for non-intervening envs
        saved_phase = self.expert_agent._phase.copy()
        saved_counter = self.expert_agent._grasp_counter.copy()

        obs_dict = {"state": obs[:, np.newaxis, :]}
        expert_result = self.expert_agent.act(obs_dict)
        expert_actions_raw = expert_result["actions"]  # (n_envs, D)

        non_int_mask = ~mask
        self.expert_agent._phase[non_int_mask] = saved_phase[non_int_mask]
        self.expert_agent._grasp_counter[non_int_mask] = saved_counter[non_int_mask]
        int_count = np.sum(mask)
        self.intervention_steps += int_count

        # For SAC mode, we must inverse-map expert actions to noise
        noise_for_env = learned_noise_action.copy()
        buffer_action = learned_buffer_action.copy()

        if int_count > 0 and self.mapper is not None:
            int_obs = torch.tensor(obs[mask], device=self.device, dtype=torch.float32)
            expert_chunked = np.tile(expert_actions_raw[mask], (1, self.act_steps))
            int_targets = torch.tensor(
                expert_chunked.reshape(-1, self.act_steps, self.action_dim),
                device=self.device, dtype=torch.float32,
            )
            mapped_noise, recon_error = self.mapper.map(int_obs, int_targets)
            mapped_noise_flat = mapped_noise.reshape(-1, self.act_steps * self.action_dim).cpu().numpy()

            noise_for_env[mask] = mapped_noise_flat
            buffer_action[mask] = scale_action_fn(mapped_noise_flat)

        return noise_for_env, buffer_action, self._intervening.copy(), new_takeover

    def sample_expert_noise(self, batch_size, device=None):
        """Sample a batch of (obs, noise) pairs from the expert noise buffer.

        Parameters
        ----------
        batch_size : int
            Number of pairs to sample.
        device : torch.device or str, optional
            Device to place tensors on. Defaults to self.device.

        Returns
        -------
        (obs_batch, noise_batch) : tuple of tensors, or None if buffer empty.
            obs_batch: (B, obs_dim)
            noise_batch: (B, act_steps, action_dim)
        """
        if len(self._expert_noise_buffer) == 0:
            return None
        device = device or self.device
        n = min(batch_size, len(self._expert_noise_buffer))
        indices = np.random.randint(0, len(self._expert_noise_buffer), size=n)
        obs_list = [self._expert_noise_buffer[i][0] for i in indices]
        noise_list = [self._expert_noise_buffer[i][1] for i in indices]
        obs_batch = torch.stack(obs_list).to(device)
        noise_batch = torch.stack(noise_list).to(device)
        return obs_batch, noise_batch

    def get_intervention_stats(self):
        """Return intervention statistics for logging."""
        if self.total_steps == 0:
            return {}
        rate = self.intervention_steps / self.total_steps
        stats = {
            "intervention/rate": rate,
            "intervention/total_steps": self.total_steps,
            "intervention/expert_steps": self.intervention_steps,
        }
        if self._expert_noise_buffer:
            stats["intervention/expert_noise_buffer_size"] = len(self._expert_noise_buffer)
        if len(self.expert_transition_buffer) > 0:
            stats["intervention/expert_transition_buffer_size"] = len(self.expert_transition_buffer)
        return stats

    def reset_stats(self):
        """Reset logging counters."""
        self.total_steps = 0
        self.intervention_steps = 0
