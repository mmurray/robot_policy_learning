"""
SB3-based DSRL Trainer: Finetune diffusion policy via SB3 SAC/DSRL.

Supports two algorithms:
- dsrl_sac: SAC learns in noise space, DiffusionPolicyEnvWrapper converts noise->actions
- dsrl_na: DSRL (noise-action) learns in action space with noise critic

Supports optional synthetic interventions during rollout collection:
- direct_action: Expert actions stored directly in replay buffer (NA only)
- direct_action_plus_noise: Expert actions + inverse-mapped noise (NA only)
- inverse_noise: Expert actions inverse-mapped to noise space (SAC or NA)

Designed to run via the standard train_model harness:
    python -m rpl.scripts.train_model experiment=robomimic/lift_dsrl model.network_path=...

Reference: https://arxiv.org/abs/2410.02169
"""

import os
import logging
import numpy as np
import torch
import wandb
from gymnasium import spaces

from stable_baselines3 import SAC
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecEnvWrapper
from stable_baselines3.common.callbacks import CheckpointCallback, BaseCallback
from stable_baselines3.common.type_aliases import RolloutReturn, TrainFreq, TrainFrequencyUnit
from stable_baselines3.common.utils import should_collect_more_steps

from rpl.trainers.base_trainer import BaseTrainer
from rpl.envs.wrappers.dsrl_wrappers import FlatDictObsWrapper, ActionChunkWrapper

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helper classes (moved from train_dsrl.py)
# ---------------------------------------------------------------------------

class BasePolicyWrapper:
    """Wraps a frozen DiffusionModel for noise -> action inference."""

    def __init__(self, diffusion_model, device="cuda:0"):
        self.model = diffusion_model
        self.device = device
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False

    def __call__(self, obs, initial_noise, return_numpy=True):
        """
        Args:
            obs: tensor (B, obs_dim) on device
            initial_noise: tensor (B, act_steps, action_dim) on device
        Returns:
            actions: (B, act_steps, action_dim) numpy or tensor
        """
        cond = {"state": obs}
        with torch.no_grad():
            actions = self.model(cond, deterministic=True, initial_noise=initial_noise)
        if return_numpy:
            return actions.cpu().numpy()
        return actions


class DiffusionPolicyEnvWrapper(VecEnvWrapper):
    """Wraps a VecEnv so the action space becomes noise space.

    Internally converts noise -> actions via frozen diffusion model.
    The SAC agent learns in noise space [-action_magnitude, action_magnitude].
    Only used for dsrl_sac algorithm.
    """

    def __init__(self, venv, action_horizon, action_dim, action_magnitude,
                 base_policy, obs_dim, device):
        super().__init__(venv)
        self.action_horizon = action_horizon
        self.action_dim = action_dim
        self.device = device
        self.base_policy = base_policy

        # Override action space to noise space
        self.action_space = spaces.Box(
            low=-action_magnitude * np.ones(action_dim * action_horizon, dtype=np.float32),
            high=action_magnitude * np.ones(action_dim * action_horizon, dtype=np.float32),
            dtype=np.float32,
        )
        self.observation_space = spaces.Box(
            low=-np.inf * np.ones(obs_dim, dtype=np.float32),
            high=np.inf * np.ones(obs_dim, dtype=np.float32),
            dtype=np.float32,
        )
        self.obs = None

    def step_async(self, actions):
        # actions: noise (num_envs, action_dim * action_horizon) as numpy
        noise = torch.tensor(actions, device=self.device, dtype=torch.float32)
        noise = noise.view(-1, self.action_horizon, self.action_dim)
        obs_tensor = torch.tensor(self.obs, device=self.device, dtype=torch.float32)

        # Convert noise -> actions via frozen diffusion model
        diffused_actions = self.base_policy(obs_tensor, noise)
        self.venv.step_async(diffused_actions)

    def step_wait(self):
        obs, rewards, dones, infos = self.venv.step_wait()
        self.obs = obs
        return obs, rewards, dones, infos

    def reset(self):
        obs = self.venv.reset()
        self.obs = obs
        return obs

    def seed(self, seed=None):
        if hasattr(self.venv, 'seed'):
            self.venv.seed(seed)


class LoggingCallback(BaseCallback):
    """Evaluates the DSRL policy and logs metrics. Matches DSRL reference implementation."""

    def __init__(self, eval_env, eval_freq, eval_episodes,
                 act_steps, max_steps, num_train_env, num_eval_env,
                 reward_offset=0, algorithm='dsrl_sac',
                 use_wandb=False, save_path=None, verbose=0,
                 intervention_handler=None):
        super().__init__(verbose)
        self.eval_env = eval_env
        self.eval_freq = eval_freq
        self.eval_episodes = eval_episodes
        self.act_steps = act_steps
        self.max_steps = max_steps
        self.num_train_env = num_train_env
        self.num_eval_env = num_eval_env
        self.reward_offset = reward_offset
        self.algorithm = algorithm
        self.use_wandb = use_wandb
        self.save_path = save_path
        self.intervention_handler = intervention_handler

        self.log_count = 0
        self.total_timesteps = 0
        self.total_reward = 0
        self.episode_rewards = []
        self.episode_lengths = []
        self.episode_success = np.zeros(num_train_env)
        self.episode_completed = np.zeros(num_train_env)
        self.best_success_rate = 0.0

    def _on_step(self):
        # Track training metrics
        for info in self.locals['infos']:
            if 'episode' in info:
                self.episode_rewards.append(info['episode']['r'])
                self.episode_lengths.append(info['episode']['l'])

        rew = self.locals['rewards']
        self.total_reward += np.mean(rew)
        self.episode_success[rew > -self.reward_offset] = 1
        self.episode_completed[self.locals['dones']] = 1
        self.total_timesteps += self.act_steps * self.model.n_envs

        # Log training metrics
        if self.n_calls % self.max_steps == 0:
            if len(self.episode_rewards) > 0 and self.use_wandb:
                self.log_count += 1
                log_dict = {
                    "train/ep_len_mean": np.mean(self.episode_lengths),
                    "train/ep_rew_mean": np.mean(self.episode_rewards),
                    "train/rew_mean": self.total_reward,
                    "train/timesteps": self.total_timesteps,
                }
                if np.sum(self.episode_completed) > 0:
                    log_dict["train/success_rate"] = (
                        np.sum(self.episode_success) / np.sum(self.episode_completed)
                    )
                try:
                    log_dict["train/ent_coef"] = self.locals['self'].logger.name_to_value['train/ent_coef']
                    log_dict["train/actor_loss"] = self.locals['self'].logger.name_to_value['train/actor_loss']
                    log_dict["train/critic_loss"] = self.locals['self'].logger.name_to_value['train/critic_loss']
                except KeyError:
                    pass
                if self.algorithm == 'dsrl_na':
                    try:
                        log_dict["train/noise_critic_loss"] = self.locals['self'].logger.name_to_value['train/noise_critic_loss']
                    except KeyError:
                        pass
                try:
                    log_dict["train/expert_critic_loss"] = self.locals['self'].logger.name_to_value['train/expert_critic_loss']
                except KeyError:
                    pass
                # Log intervention stats
                if self.intervention_handler is not None:
                    int_stats = self.intervention_handler.get_intervention_stats()
                    log_dict.update(int_stats)
                    self.intervention_handler.reset_stats()
                wandb.log(log_dict, step=self.log_count)

                self.episode_rewards = []
                self.episode_lengths = []
                self.total_reward = 0
                self.episode_success = np.zeros(self.num_train_env)
                self.episode_completed = np.zeros(self.num_train_env)

        # Evaluate
        if self.n_calls % self.eval_freq == 0:
            self._evaluate(self.locals['self'], deterministic=False)

        return True

    def _evaluate(self, agent, deterministic=False):
        env = self.eval_env
        with torch.no_grad():
            success_rates = []
            rew_total, total_ep = 0, 0
            rew_ep = np.zeros(self.num_eval_env)

            # eval_episodes is num_episodes / num_eval_env (number of full sweeps)
            for i in range(self.eval_episodes):
                obs = env.reset()
                success_i = np.zeros(obs.shape[0])
                for _ in range(self.max_steps):
                    if self.algorithm == 'dsrl_na':
                        action, _ = agent.predict_diffused(obs, deterministic=deterministic)
                    else:
                        action, _ = agent.predict(obs, deterministic=deterministic)
                    next_obs, reward, done, info = env.step(action)
                    obs = next_obs
                    rew_ep += reward
                    rew_total += np.sum(rew_ep[done])
                    rew_ep[done] = 0
                    total_ep += np.sum(done)
                    success_i[reward > -self.reward_offset] = 1
                success_rates.append(success_i.mean())

            success_rate = np.mean(success_rates)
            avg_rew = rew_total / total_ep if total_ep > 0 else 0

        log.info(
            f"[Eval @ {self.total_timesteps} steps] "
            f"SR={success_rate:.3f} | R={avg_rew:.2f}"
        )

        if self.use_wandb:
            name = "eval_det" if deterministic else "eval"
            wandb.log({
                f"{name}/success_rate": success_rate,
                f"{name}/reward": avg_rew,
                f"{name}/timesteps": self.total_timesteps,
            }, step=self.log_count)

        if success_rate > self.best_success_rate:
            self.best_success_rate = success_rate
            if self.save_path:
                self.model.save(os.path.join(self.save_path, "best_model"))
                log.info(f"New best SR={success_rate:.3f}, saved model")

    def set_timesteps(self, timesteps):
        self.total_timesteps = timesteps


# ---------------------------------------------------------------------------
# Replay buffer seeding functions
# ---------------------------------------------------------------------------

def _collect_rollouts_dsrl_sac(sac_model, env, num_steps, action_magnitude):
    """Seed replay buffer with noise-space rollouts (dsrl_sac)."""
    n_envs = env.num_envs
    noise_dim = env.action_space.shape[0]

    obs = env.reset()
    for i in range(num_steps):
        noise = np.random.randn(n_envs, noise_dim).astype(np.float32)
        noise = np.clip(noise, -action_magnitude, action_magnitude)

        next_obs, reward, done, info = env.step(noise)
        buffer_action = sac_model.policy.scale_action(noise)
        sac_model.replay_buffer.add(obs, next_obs, buffer_action, reward, done, info)
        obs = next_obs

    log.info(f"Collected {num_steps * n_envs} initial transitions (dsrl_sac)")


def _collect_rollouts_dsrl_na(sb3_model, env, num_steps, base_policy,
                               device, act_steps, action_dim):
    """Seed replay buffer with diffused-action rollouts (dsrl_na).

    Generates random noise, denoises via base policy, stores the resulting
    diffused actions in the replay buffer.
    """
    n_envs = env.num_envs

    obs = env.reset()
    for i in range(num_steps):
        noise = torch.randn(n_envs, act_steps, action_dim).to(device=device)
        action = base_policy(
            torch.tensor(obs, device=device, dtype=torch.float32),
            noise
        )
        next_obs, reward, done, info = env.step(action)

        # dsrl_na stores diffused actions (flattened)
        action_store = action.reshape(-1, act_steps * action_dim)
        sb3_model.replay_buffer.add(
            obs=obs,
            next_obs=next_obs,
            action=action_store,
            reward=reward,
            done=done,
            infos=info,
        )
        obs = next_obs

    sb3_model.replay_buffer.final_offline_step()
    log.info(f"Collected {num_steps * n_envs} initial transitions (dsrl_na)")


def _is_robomimic_env(env_name):
    """Check if the environment is a robomimic task."""
    return env_name in ['lift', 'can', 'square', 'transport']


# ---------------------------------------------------------------------------
# Intervention-aware SB3 subclasses
# ---------------------------------------------------------------------------

class DSRLWithInterventions:
    """Mixin that overrides collect_rollouts on DSRL for intervention support.

    Applied via _patch_collect_rollouts() after DSRL model creation to avoid
    inheriting from the DSRL class at import time (which requires SB3 DSRL).
    """

    @staticmethod
    def patched_collect_rollouts(self, env, callback, train_freq, replay_buffer,
                                  action_noise=None, learning_starts=0,
                                  log_interval=None):
        """collect_rollouts with intervention injection for DSRL-NA."""
        handler = self._intervention_handler
        if handler is None:
            # Fallback to original
            return self._original_collect_rollouts(
                env, callback, train_freq, replay_buffer,
                action_noise, learning_starts, log_interval,
            )

        self.policy.set_training_mode(False)
        num_collected_steps, num_collected_episodes = 0, 0

        assert train_freq.frequency > 0
        if env.num_envs > 1:
            assert train_freq.unit == TrainFrequencyUnit.STEP

        if self.use_sde:
            self.actor.reset_noise(env.num_envs)

        # Initialize handler on first call
        if handler._intervening is None:
            handler.on_episode_reset(self._last_obs)

        callback.on_rollout_start()
        continue_training = True

        while should_collect_more_steps(train_freq, num_collected_steps, num_collected_episodes):
            if self.use_sde and self.sde_sample_freq > 0 and num_collected_steps % self.sde_sample_freq == 0:
                self.actor.reset_noise(env.num_envs)

            # Get learned policy action (diffused)
            actions, buffer_actions = self._sample_action(learning_starts, action_noise, env.num_envs)

            # Check intervention and potentially replace actions
            action_for_env, buffer_action, is_intervention, is_new_takeover = handler.process_step(
                self._last_obs, actions, buffer_actions,
            )

            # Step environment with (possibly expert) action
            new_obs, rewards, dones, infos = env.step(action_for_env)

            # Reward shaping
            if handler.reward_takeover_penalty != 0 and np.any(is_new_takeover):
                rewards[is_new_takeover] += handler.reward_takeover_penalty
            if handler.reward_expert_bonus != 0 and np.any(is_intervention):
                rewards[is_intervention] += handler.reward_expert_bonus

            self.num_timesteps += env.num_envs
            num_collected_steps += 1

            callback.update_locals(locals())
            if not callback.on_step():
                return RolloutReturn(num_collected_steps * env.num_envs, num_collected_episodes, continue_training=False)

            self._update_info_buffer(infos, dones)

            # Store (possibly expert) action in buffer
            self._store_transition(replay_buffer, buffer_action, new_obs, rewards, dones, infos)

            # Store expert transitions in separate buffer for critic training
            if np.any(is_intervention):
                mask = is_intervention
                handler.expert_transition_buffer.add(
                    obs=self._last_obs[mask],
                    actions=buffer_action[mask],
                    rewards=rewards[mask],
                    next_obs=new_obs[mask],
                    dones=dones[mask],
                )

            self._update_current_progress_remaining(self.num_timesteps, self._total_timesteps)
            self._on_step()

            # Handle episode resets
            done_indices = np.where(dones)[0]
            for idx in done_indices:
                num_collected_episodes += 1
                self._episode_num += 1
                if action_noise is not None:
                    kwargs = dict(indices=[idx]) if env.num_envs > 1 else {}
                    action_noise.reset(**kwargs)
                if log_interval is not None and self._episode_num % log_interval == 0:
                    self.dump_logs()

            # Reset handler for done envs
            if len(done_indices) > 0:
                handler.on_episode_reset(new_obs, done_indices)

        callback.on_rollout_end()
        return RolloutReturn(num_collected_steps * env.num_envs, num_collected_episodes, continue_training)


class SACWithInterventions:
    """Mixin that overrides collect_rollouts on SAC for intervention support.

    For DSRL-SAC, the buffer stores noise. The DiffusionPolicyEnvWrapper
    converts noise -> actions. Intervention must inverse-map expert actions
    to noise space.
    """

    @staticmethod
    def patched_collect_rollouts(self, env, callback, train_freq, replay_buffer,
                                  action_noise=None, learning_starts=0,
                                  log_interval=None):
        """collect_rollouts with intervention injection for DSRL-SAC."""
        handler = self._intervention_handler
        if handler is None:
            return self._original_collect_rollouts(
                env, callback, train_freq, replay_buffer,
                action_noise, learning_starts, log_interval,
            )

        self.policy.set_training_mode(False)
        num_collected_steps, num_collected_episodes = 0, 0

        assert train_freq.frequency > 0
        if env.num_envs > 1:
            assert train_freq.unit == TrainFrequencyUnit.STEP

        if self.use_sde:
            self.actor.reset_noise(env.num_envs)

        # Initialize handler on first call
        # For SAC, _last_obs is from the wrapped env (noise space),
        # but we need raw obs for distance computation.
        # The wrapper stores the raw obs in env.obs.
        raw_obs = env.obs if hasattr(env, 'obs') and env.obs is not None else self._last_obs
        if handler._intervening is None:
            handler.on_episode_reset(raw_obs)

        callback.on_rollout_start()
        continue_training = True

        while should_collect_more_steps(train_freq, num_collected_steps, num_collected_episodes):
            if self.use_sde and self.sde_sample_freq > 0 and num_collected_steps % self.sde_sample_freq == 0:
                self.actor.reset_noise(env.num_envs)

            # Get learned policy noise action
            actions, buffer_actions = self._sample_action(learning_starts, action_noise, env.num_envs)

            # Check intervention — use raw obs for distance computation
            raw_obs = env.obs if hasattr(env, 'obs') and env.obs is not None else self._last_obs
            noise_for_env, buffer_action, is_intervention, is_new_takeover = handler.process_step_sac(
                raw_obs, actions, buffer_actions, self.policy.scale_action,
            )

            # Step environment (wrapper converts noise -> diffused action)
            new_obs, rewards, dones, infos = env.step(noise_for_env)

            # Reward shaping
            if handler.reward_takeover_penalty != 0 and np.any(is_new_takeover):
                rewards[is_new_takeover] += handler.reward_takeover_penalty
            if handler.reward_expert_bonus != 0 and np.any(is_intervention):
                rewards[is_intervention] += handler.reward_expert_bonus

            self.num_timesteps += env.num_envs
            num_collected_steps += 1

            callback.update_locals(locals())
            if not callback.on_step():
                return RolloutReturn(num_collected_steps * env.num_envs, num_collected_episodes, continue_training=False)

            self._update_info_buffer(infos, dones)
            self._store_transition(replay_buffer, buffer_action, new_obs, rewards, dones, infos)

            # Store expert transitions in separate buffer for critic training
            if np.any(is_intervention):
                mask = is_intervention
                raw_obs_store = env.obs if hasattr(env, 'obs') and env.obs is not None else self._last_obs
                handler.expert_transition_buffer.add(
                    obs=raw_obs_store[mask],
                    actions=buffer_action[mask],
                    rewards=rewards[mask],
                    next_obs=new_obs[mask],
                    dones=dones[mask],
                )

            self._update_current_progress_remaining(self.num_timesteps, self._total_timesteps)
            self._on_step()

            done_indices = np.where(dones)[0]
            for idx in done_indices:
                num_collected_episodes += 1
                self._episode_num += 1
                if action_noise is not None:
                    kwargs = dict(indices=[idx]) if env.num_envs > 1 else {}
                    action_noise.reset(**kwargs)
                if log_interval is not None and self._episode_num % log_interval == 0:
                    self.dump_logs()

            if len(done_indices) > 0:
                raw_obs_new = env.obs if hasattr(env, 'obs') and env.obs is not None else new_obs
                handler.on_episode_reset(raw_obs_new, done_indices)

        callback.on_rollout_end()
        return RolloutReturn(num_collected_steps * env.num_envs, num_collected_episodes, continue_training)


def _patch_update_noise_critic(sb3_model, handler):
    """Monkey-patch update_noise_critic on a DSRL instance for expert noise distillation.

    Adds an extra distillation loss term from the handler's expert noise buffer
    on top of the original random-noise distillation.  Only applies when the
    intervention mode is 'direct_action_plus_noise'.
    """
    import types
    import torch.nn.functional as F

    original_update = sb3_model.update_noise_critic

    def patched_update_noise_critic(self, replay_data):
        # Original distillation from random noise
        original_loss = original_update(replay_data)

        # Additional distillation from expert noise pairs
        expert_batch = handler.sample_expert_noise(
            batch_size=min(64, len(handler._expert_noise_buffer)),
        )
        if expert_batch is None:
            return original_loss

        expert_obs, expert_noise = expert_batch  # (B, obs_dim), (B, act_steps, action_dim)

        with torch.no_grad():
            diffused_actions = self.diffusion_policy(expert_obs, expert_noise, return_numpy=False)
            diffused_actions_flat = diffused_actions.reshape(
                -1, self.diffusion_act_chunk * self.diffusion_act_dim
            )
            target_q = self.critic(expert_obs, diffused_actions_flat)

        # Scale expert noise for noise critic input (matches original method)
        expert_noise_flat = expert_noise.reshape(
            -1, self.diffusion_act_chunk * self.diffusion_act_dim
        ).detach().cpu().numpy()
        expert_noise_scaled = torch.tensor(
            self.policy.scale_action(expert_noise_flat)
        ).to(self.device)

        pred_q = self.critic_noise(expert_obs, expert_noise_scaled)

        expert_loss = sum(
            0.5 * F.mse_loss(tq.detach(), pq)
            for tq, pq in zip(target_q, pred_q)
        )
        return original_loss + expert_loss

    sb3_model.update_noise_critic = types.MethodType(patched_update_noise_critic, sb3_model)
    log.info("Patched update_noise_critic with expert noise distillation")


def _patch_train_expert_critic(sb3_model, handler, expert_critic_grad_steps=5,
                                expert_critic_weight=1.0):
    """Monkey-patch train() to add extra critic gradient steps on expert data.

    After each SB3 train() call, performs additional critic updates sampling
    exclusively from the expert transition buffer.  This biases the critic
    toward accurate valuations of expert-quality states.
    """
    import types
    import torch.nn.functional as F

    original_train = sb3_model.train

    def patched_train(self, gradient_steps, batch_size):
        original_train(gradient_steps, batch_size)

        expert_buf = handler.expert_transition_buffer
        if len(expert_buf) < batch_size:
            return

        total_expert_critic_loss = 0.0
        for _ in range(expert_critic_grad_steps):
            expert_data = expert_buf.sample(batch_size, self.device)

            with torch.no_grad():
                # Get next actions from the actor (matches SB3 SAC target computation)
                next_actions, next_log_prob = self.actor.action_log_prob(
                    expert_data.next_observations
                )
                # Compute target Q values from target critic
                target_q_values = torch.cat(
                    self.critic_target(expert_data.next_observations, next_actions),
                    dim=1,
                )
                target_q, _ = torch.min(target_q_values, dim=1, keepdim=True)
                # Subtract entropy term (SAC-style)
                ent_coef = torch.exp(self.log_ent_coef.detach())
                target_q = target_q - ent_coef * next_log_prob.reshape(-1, 1)
                # TD target
                target_q = expert_data.rewards + (1 - expert_data.dones) * self.gamma * target_q

            # Current Q estimates
            current_q_values = self.critic(
                expert_data.observations, expert_data.actions
            )
            critic_loss = expert_critic_weight * sum(
                F.mse_loss(current_q, target_q)
                for current_q in current_q_values
            )

            self.critic.optimizer.zero_grad()
            critic_loss.backward()
            self.critic.optimizer.step()
            total_expert_critic_loss += critic_loss.item()

        # Log the expert critic loss
        avg_loss = total_expert_critic_loss / expert_critic_grad_steps
        self.logger.record("train/expert_critic_loss", avg_loss)

    sb3_model.train = types.MethodType(patched_train, sb3_model)
    log.info(
        f"Patched train() with expert critic updates "
        f"(grad_steps={expert_critic_grad_steps}, weight={expert_critic_weight})"
    )


def _patch_collect_rollouts(sb3_model, handler):
    """Monkey-patch collect_rollouts on an SB3 model instance.

    Stores the original method and attaches the intervention handler.
    Uses a bound-method approach to avoid subclassing SB3 at import time.
    Also patches save() to exclude unpicklable intervention attributes.
    """
    import types

    sb3_model._intervention_handler = handler
    sb3_model._original_collect_rollouts = sb3_model.collect_rollouts

    # Determine which patch to apply
    from stable_baselines3 import DSRL
    if isinstance(sb3_model, DSRL):
        patched = DSRLWithInterventions.patched_collect_rollouts
    else:
        patched = SACWithInterventions.patched_collect_rollouts

    sb3_model.collect_rollouts = types.MethodType(patched, sb3_model)

    # Patch save() to strip unpicklable instance overrides before serializing.
    # SB3's save() pickles __dict__, so we must remove all instance-level
    # method overrides and handler refs, then restore after.
    _unpicklable_attrs = [
        '_intervention_handler', '_original_collect_rollouts',
        'collect_rollouts', 'update_noise_critic', 'train', 'save',
    ]

    def _save_without_handler(path, *args, **kwargs):
        stashed = {}
        for attr in _unpicklable_attrs:
            if attr in sb3_model.__dict__:
                stashed[attr] = sb3_model.__dict__.pop(attr)
        try:
            # Call the class-level save (original, unpatched)
            type(sb3_model).save(sb3_model, path, *args, **kwargs)
        finally:
            sb3_model.__dict__.update(stashed)

    sb3_model.save = _save_without_handler


# ---------------------------------------------------------------------------
# DSRLTrainer
# ---------------------------------------------------------------------------

class DSRLTrainer(BaseTrainer):
    """
    SB3-based DSRL Trainer: Finetuning diffusion policies via SAC/DSRL.

    Creates its own SB3-compatible vectorized envs (SubprocVecEnv)
    instead of using BaseTrainer's AsyncVectorEnv. Sets num_envs=0
    so BaseTrainer skips env creation in __configure__.
    """

    def __init__(
        self,
        # SB3/DSRL algorithm params
        algorithm,
        utd,
        layer_size,
        num_layers,
        n_critics,
        use_layer_norm,
        noise_critic_grad_steps,
        critic_backup_combine_type,
        # Optimization
        actor_lr,
        batch_size,
        tau,
        gamma,
        ent_coef,
        target_ent,
        train_freq,
        # SB3 env params
        n_envs,
        n_eval_envs,
        max_episode_steps,
        reward_offset,
        action_magnitude,
        # RL training
        init_rollout_steps,
        total_timesteps,
        eval_freq,
        n_eval_episodes,
        save_freq,
        buffer_size,
        # Dims
        act_steps,
        obs_dim,
        action_dim,
        # Robomimic-specific (optional)
        env_name=None,
        env_meta_path=None,
        normalization_path=None,
        low_dim_keys=None,
        # Intervention settings
        intervention_mode=None,
        intervention_config=None,
        **kwargs,
    ):
        # Force num_envs=0 so BaseTrainer doesn't create envs
        kwargs['num_envs'] = 0
        super().__init__(**kwargs)

        # SB3/DSRL params
        self.algorithm = algorithm
        self.utd = utd
        self.layer_size = layer_size
        self.num_layers = num_layers
        self.n_critics = n_critics
        self.use_layer_norm = use_layer_norm
        self.noise_critic_grad_steps = noise_critic_grad_steps
        self.critic_backup_combine_type = critic_backup_combine_type

        # Optimization
        self.actor_lr = actor_lr
        self.batch_size = batch_size
        self.tau = tau
        self.gamma = gamma
        self.ent_coef = ent_coef
        self.target_ent = target_ent
        self.train_freq = train_freq

        # SB3 env params
        self.n_envs = n_envs
        self.n_eval_envs = n_eval_envs
        self.max_episode_steps = max_episode_steps
        self.reward_offset = reward_offset
        self.action_magnitude = action_magnitude

        # RL training
        self.init_rollout_steps = init_rollout_steps
        self.total_timesteps = total_timesteps
        self.eval_freq = eval_freq
        self.n_eval_episodes = n_eval_episodes
        self.save_freq = save_freq
        self.buffer_size = buffer_size

        # Dims
        self.act_steps = act_steps
        self.obs_dim = obs_dim
        self.action_dim = action_dim

        # Robomimic-specific
        self.env_name = env_name
        self.env_meta_path = env_meta_path
        self.normalization_path = normalization_path
        self.low_dim_keys = low_dim_keys

        # Intervention
        self.intervention_mode = intervention_mode
        self.intervention_config = intervention_config or {}

    def _make_robomimic_env_fn(self):
        """Create an env factory for robomimic environments."""
        env_name = self.env_name
        normalization_path = self.normalization_path
        low_dim_keys = list(self.low_dim_keys)
        env_meta_path = self.env_meta_path
        reward_offset = self.reward_offset
        act_steps = self.act_steps
        obs_dim = self.obs_dim
        max_episode_steps = self.max_episode_steps

        def _make():
            from rpl.envs.wrappers.robomimic_wrappers import (
                make_robomimic_env as _make_rm_env,
                ObservationWrapperRobomimic,
            )
            env = _make_rm_env(
                env=env_name,
                normalization_path=normalization_path,
                low_dim_keys=low_dim_keys,
                env_meta_path=env_meta_path,
            )
            env = ObservationWrapperRobomimic(env, reward_offset=reward_offset)
            env = ActionChunkWrapper(
                env,
                act_steps=act_steps,
                obs_dim=obs_dim,
                max_episode_steps=max_episode_steps,
            )
            return env

        return _make

    def _make_gymnasium_env_fn(self):
        """Create a gymnasium env factory for gym-based environments."""
        import hydra as _hydra
        cfg = self.cfg  # Set by __configure__
        act_steps = self.act_steps
        obs_dim = self.obs_dim
        max_episode_steps = self.max_episode_steps

        def _make():
            env = _hydra.utils.instantiate(cfg.env)
            env = FlatDictObsWrapper(env, key="state")
            env = ActionChunkWrapper(
                env,
                act_steps=act_steps,
                obs_dim=obs_dim,
                max_episode_steps=max_episode_steps,
            )
            return env

        return _make

    def _make_env_fn(self):
        """Select the appropriate env factory."""
        if _is_robomimic_env(self.env_name):
            return self._make_robomimic_env_fn()
        else:
            return self._make_gymnasium_env_fn()

    def _create_intervention_handler(self, base_policy):
        """Instantiate the intervention handler with expert agent and mapper."""
        from rpl.agents.planners.robomimic_lift_expert_agent import RobomimicLiftExpertAgent
        from rpl.trainers.dsrl_intervention_handler import DSRLInterventionHandler

        cfg = self.intervention_config

        # Create expert agent
        expert_agent = RobomimicLiftExpertAgent(
            normalization_path=self.normalization_path,
        )

        # Create inverse noise mapper if needed
        inverse_noise_mapper = None
        needs_mapper = self.intervention_mode in ('direct_action_plus_noise', 'inverse_noise')
        if needs_mapper:
            from rpl.models.diffusion.inverse_noise_mapper import InverseNoiseMapper
            inverse_noise_mapper = InverseNoiseMapper(
                diffusion_model=self.model,
                device=self.device,
                lr=cfg.get('inverse_lr', 0.1),
                optimizer_steps=cfg.get('inverse_optimizer_steps', 10),
                n_restarts=cfg.get('inverse_n_restarts', 1),
                regularization_weight=cfg.get('inverse_regularization', 0.01),
                ddim_steps_override=cfg.get('inverse_ddim_steps_override', None),
                compile_model=cfg.get('inverse_compile_model', True),
                inversion_method=cfg.get('inverse_inversion_method', 'hybrid'),
                ddim_inversion_steps=cfg.get('inverse_ddim_inversion_steps', None),
            )

        handler = DSRLInterventionHandler(
            expert_agent=expert_agent,
            normalization_path=self.normalization_path,
            inverse_noise_mapper=inverse_noise_mapper,
            mode=self.intervention_mode,
            base_policy=base_policy,
            act_steps=self.act_steps,
            action_dim=self.action_dim,
            device=self.device,
            takeover_threshold=cfg.get('takeover_threshold', 0.05),
            warmup_steps=cfg.get('warmup_steps', 20),
            intervention_rate=cfg.get('intervention_rate', 1.0),
            reward_takeover_penalty=cfg.get('reward_takeover_penalty', 0.0),
            reward_expert_bonus=cfg.get('reward_expert_bonus', 0.0),
            expert_noise_buffer_size=cfg.get('expert_noise_buffer_size', 5000),
            expert_transition_buffer_size=cfg.get('expert_transition_buffer_size', 10000),
        )

        return handler

    def train(self):
        device = self.device
        algorithm = self.algorithm

        # self.model is the DiffusionModel (instantiated by Hydra from cfg.model)
        log.info("Wrapping pretrained diffusion model as frozen base policy...")
        base_policy = BasePolicyWrapper(self.model, device=device)
        log.info(
            f"Diffusion model ready "
            f"({sum(p.numel() for p in self.model.parameters())} params)"
        )

        # Create SB3 vectorized environments
        env_fn = self._make_env_fn()
        vec_env_cls = SubprocVecEnv if self.n_envs > 1 else DummyVecEnv
        env = make_vec_env(env_fn, n_envs=self.n_envs, vec_env_cls=vec_env_cls)
        eval_env = make_vec_env(env_fn, n_envs=self.n_eval_envs, vec_env_cls=vec_env_cls)

        env.seed(self.seed + 1)
        eval_env.seed(self.seed + self.n_envs + 1)

        # For dsrl_sac, wrap envs with noise -> action conversion
        if algorithm == 'dsrl_sac':
            env = DiffusionPolicyEnvWrapper(
                env,
                action_horizon=self.act_steps,
                action_dim=self.action_dim,
                action_magnitude=self.action_magnitude,
                base_policy=base_policy,
                obs_dim=self.obs_dim,
                device=device,
            )
            eval_env = DiffusionPolicyEnvWrapper(
                eval_env,
                action_horizon=self.act_steps,
                action_dim=self.action_dim,
                action_magnitude=self.action_magnitude,
                base_policy=base_policy,
                obs_dim=self.obs_dim,
                device=device,
            )

        # SAC/DSRL policy kwargs
        post_linear_modules = None
        if self.use_layer_norm:
            post_linear_modules = [torch.nn.LayerNorm]

        net_arch = [self.layer_size] * self.num_layers
        policy_kwargs = dict(
            net_arch=dict(pi=net_arch, qf=net_arch),
            activation_fn=torch.nn.Tanh,
            log_std_init=0.0,
            post_linear_modules=post_linear_modules,
            n_critics=self.n_critics,
        )

        # Handle auto entropy / target_entropy
        ent_coef = "auto" if self.ent_coef == -1 else self.ent_coef
        target_entropy = "auto" if self.target_ent == -1 else self.target_ent

        # Create SB3 model
        output_dir = self.output_dir
        if algorithm == 'dsrl_sac':
            sb3_model = SAC(
                "MlpPolicy",
                env,
                learning_rate=self.actor_lr,
                buffer_size=self.buffer_size,
                learning_starts=1,
                batch_size=self.batch_size,
                tau=self.tau,
                gamma=self.gamma,
                train_freq=self.train_freq,
                gradient_steps=self.utd,
                ent_coef=ent_coef,
                target_update_interval=1,
                target_entropy=target_entropy,
                verbose=1,
                policy_kwargs=policy_kwargs,
                tensorboard_log=os.path.join(output_dir, "tb_logs"),
            )
        elif algorithm == 'dsrl_na':
            from stable_baselines3 import DSRL

            sb3_model = DSRL(
                "MlpPolicy",
                env,
                learning_rate=self.actor_lr,
                buffer_size=self.buffer_size,
                learning_starts=1,
                batch_size=self.batch_size,
                tau=self.tau,
                gamma=self.gamma,
                train_freq=self.train_freq,
                gradient_steps=self.utd,
                ent_coef=ent_coef,
                target_update_interval=1,
                target_entropy=target_entropy,
                verbose=1,
                policy_kwargs=policy_kwargs,
                tensorboard_log=os.path.join(output_dir, "tb_logs"),
                diffusion_policy=base_policy,
                diffusion_act_dim=(self.act_steps, self.action_dim),
                noise_critic_grad_steps=self.noise_critic_grad_steps,
                critic_backup_combine_type=self.critic_backup_combine_type,
            )
        else:
            raise ValueError(f"Unknown algorithm: {algorithm}")

        log.info(f"{algorithm} created: net_arch={net_arch}, n_critics={self.n_critics}")

        # Set up intervention handler if configured
        intervention_handler = None
        if self.intervention_mode:
            intervention_handler = self._create_intervention_handler(base_policy)
            _patch_collect_rollouts(sb3_model, intervention_handler)
            # For direct_action_plus_noise, also patch the noise critic update
            if self.intervention_mode == 'direct_action_plus_noise' and algorithm == 'dsrl_na':
                _patch_update_noise_critic(sb3_model, intervention_handler)
            # Expert critic training: extra gradient steps on expert transitions
            if self.intervention_config.get('expert_critic_enabled', False):
                _patch_train_expert_critic(
                    sb3_model, intervention_handler,
                    expert_critic_grad_steps=self.intervention_config.get('expert_critic_grad_steps', 5),
                    expert_critic_weight=self.intervention_config.get('expert_critic_weight', 1.0),
                )
            log.info(
                f"Intervention enabled: mode={self.intervention_mode}, "
                f"threshold={self.intervention_config.get('takeover_threshold', 0.05)}"
            )

        # Max steps per episode (in action chunks)
        max_steps = int(self.max_episode_steps / self.act_steps)

        # Eval/logging callback
        logging_cb = LoggingCallback(
            eval_env=eval_env,
            eval_freq=self.eval_freq,
            eval_episodes=int(self.n_eval_episodes / self.n_eval_envs),
            act_steps=self.act_steps,
            max_steps=max_steps,
            num_train_env=self.n_envs,
            num_eval_env=self.n_eval_envs,
            reward_offset=self.reward_offset,
            algorithm=algorithm,
            use_wandb=self.use_wandb,
            save_path=output_dir,
            intervention_handler=intervention_handler,
        )

        # Initial eval before training
        logging_cb.model = sb3_model
        logging_cb._evaluate(sb3_model, deterministic=False)
        logging_cb.log_count += 1

        # Seed replay buffer with base policy rollouts
        if self.init_rollout_steps > 0:
            if algorithm == 'dsrl_sac':
                _collect_rollouts_dsrl_sac(
                    sb3_model, env, self.init_rollout_steps, self.action_magnitude
                )
            elif algorithm == 'dsrl_na':
                _collect_rollouts_dsrl_na(
                    sb3_model, env, self.init_rollout_steps, base_policy,
                    device, self.act_steps, self.action_dim
                )
            logging_cb.set_timesteps(self.init_rollout_steps * self.n_envs)

        # Checkpoint callback
        checkpoint_cb = CheckpointCallback(
            save_freq=self.save_freq,
            save_path=os.path.join(output_dir, "checkpoints"),
            name_prefix="dsrl",
        )

        # Train
        log.info(f"Starting {algorithm} training for {self.total_timesteps} timesteps...")
        sb3_model.learn(
            total_timesteps=self.total_timesteps,
            callback=[checkpoint_cb, logging_cb],
        )

        # Save final model
        sb3_model.save(os.path.join(output_dir, "final_model"))
        log.info(f"Training complete. Model saved to {output_dir}")

        env.close()
        eval_env.close()
