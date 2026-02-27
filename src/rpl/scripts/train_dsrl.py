"""
DSRL Training Script: Finetune diffusion policy via SB3.

Supports two algorithms:
- dsrl_sac: SAC learns in noise space, DiffusionPolicyEnvWrapper converts noise->actions
- dsrl_na: DSRL (noise-action) learns in action space with noise critic

Reference: https://arxiv.org/abs/2410.02169

Usage:
    python -m rpl.scripts.train_dsrl \
        experiment=robomimic/lift_dsrl \
        model.network_path=/path/to/pretrained_diffusion.pt
"""

import os
import logging
import numpy as np
import torch
import wandb
import hydra
from datetime import datetime
from gymnasium import spaces

from stable_baselines3 import SAC
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecEnvWrapper
from stable_baselines3.common.callbacks import CheckpointCallback, BaseCallback

from rpl.utils.config_utils import load_config, save_config
from rpl.utils.runtime_utils import set_random_seeds
from rpl.envs.wrappers.dsrl_wrappers import FlatDictObsWrapper, ActionChunkWrapper

log = logging.getLogger(__name__)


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
                 use_wandb=False, save_path=None, verbose=0):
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


def collect_rollouts_dsrl_sac(sac_model, env, num_steps, action_magnitude):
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


def collect_rollouts_dsrl_na(model, env, num_steps, base_policy, cfg):
    """Seed replay buffer with diffused-action rollouts (dsrl_na).

    Generates random noise, denoises via base policy, stores the resulting
    diffused actions in the replay buffer.
    """
    device = cfg.device
    n_envs = env.num_envs
    act_steps = cfg.act_steps
    action_dim = cfg.action_dim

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
        model.replay_buffer.add(
            obs=obs,
            next_obs=next_obs,
            action=action_store,
            reward=reward,
            done=done,
            infos=info,
        )
        obs = next_obs

    model.replay_buffer.final_offline_step()
    log.info(f"Collected {num_steps * n_envs} initial transitions (dsrl_na)")


def make_gymnasium_env(cfg):
    """Create a gymnasium env factory for gym-based environments (e.g., point_maze)."""
    def _make():
        env = hydra.utils.instantiate(cfg.env)
        env = FlatDictObsWrapper(env, key="state")
        env = ActionChunkWrapper(
            env,
            act_steps=cfg.act_steps,
            obs_dim=cfg.obs_dim,
            max_episode_steps=cfg.max_steps,
        )
        return env
    return _make


def make_robomimic_env_fn(cfg):
    """Create an env factory for robomimic environments (e.g., lift, can, square)."""
    def _make():
        from rpl.envs.wrappers.robomimic_wrappers import (
            make_robomimic_env as _make_rm_env,
            ObservationWrapperRobomimic,
        )
        env = _make_rm_env(
            env=cfg.env_name,
            normalization_path=cfg.normalization_path,
            low_dim_keys=list(cfg.env.wrappers.robomimic_lowdim.low_dim_keys),
            env_meta_path=cfg.env_meta_path,
        )
        env = ObservationWrapperRobomimic(env, reward_offset=cfg.env.reward_offset)
        env = ActionChunkWrapper(
            env,
            act_steps=cfg.act_steps,
            obs_dim=cfg.obs_dim,
            max_episode_steps=cfg.env.max_episode_steps,
        )
        return env
    return _make


def _is_robomimic_env(cfg):
    """Check if the environment is a robomimic task."""
    return cfg.env_name in ['lift', 'can', 'square', 'transport']


def main():
    cfg = load_config()
    set_random_seeds(cfg.seed)

    dsrl = cfg.dsrl
    device = cfg.device
    algorithm = dsrl.get('algorithm', 'dsrl_sac')

    # Output directory
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_name = f"dsrl_{cfg.env_name}_{algorithm}_{timestamp}"
    output_dir = os.path.join(cfg.data_root, "training_runs", run_name)
    os.makedirs(output_dir, exist_ok=True)

    if cfg.use_wandb:
        from omegaconf import OmegaConf
        wandb.init(
            entity=cfg.wandb.entity,
            project=cfg.wandb.project,
            name=run_name,
            config=OmegaConf.to_container(cfg, resolve=True),
        )

    # Select env factory
    if _is_robomimic_env(cfg):
        env_fn = make_robomimic_env_fn(cfg)
    else:
        env_fn = make_gymnasium_env(cfg)

    # Create vectorized environments
    n_envs = cfg.env.get('n_envs', cfg.get('num_envs', 4))
    n_eval_envs = dsrl.get('n_eval_envs', cfg.env.get('n_eval_envs', 25))
    vec_env_cls = SubprocVecEnv if n_envs > 1 else DummyVecEnv

    env = make_vec_env(env_fn, n_envs=n_envs, vec_env_cls=vec_env_cls)
    eval_env = make_vec_env(env_fn, n_envs=n_eval_envs, vec_env_cls=vec_env_cls)

    env.seed(cfg.seed + 1)
    eval_env.seed(cfg.seed + n_envs + 1)

    # Load frozen diffusion policy
    log.info("Loading pretrained diffusion model...")
    diffusion_model = hydra.utils.instantiate(cfg.model)
    base_policy = BasePolicyWrapper(diffusion_model, device=device)
    log.info(
        f"Diffusion model loaded "
        f"({sum(p.numel() for p in diffusion_model.parameters())} params)"
    )

    # For dsrl_sac, wrap envs with noise -> action conversion
    if algorithm == 'dsrl_sac':
        env = DiffusionPolicyEnvWrapper(
            env,
            action_horizon=cfg.act_steps,
            action_dim=cfg.action_dim,
            action_magnitude=dsrl.action_magnitude,
            base_policy=base_policy,
            obs_dim=cfg.obs_dim,
            device=device,
        )
        eval_env = DiffusionPolicyEnvWrapper(
            eval_env,
            action_horizon=cfg.act_steps,
            action_dim=cfg.action_dim,
            action_magnitude=dsrl.action_magnitude,
            base_policy=base_policy,
            obs_dim=cfg.obs_dim,
            device=device,
        )

    # SAC/DSRL policy kwargs
    post_linear_modules = None
    if dsrl.use_layer_norm:
        post_linear_modules = [torch.nn.LayerNorm]

    net_arch = [dsrl.layer_size] * dsrl.num_layers
    policy_kwargs = dict(
        net_arch=dict(pi=net_arch, qf=net_arch),
        activation_fn=torch.nn.Tanh,
        log_std_init=0.0,
        post_linear_modules=post_linear_modules,
        n_critics=dsrl.n_critics,
    )

    # Handle auto entropy / target_entropy
    ent_coef = "auto" if dsrl.ent_coef == -1 else dsrl.ent_coef
    target_entropy = "auto" if dsrl.target_ent == -1 else dsrl.target_ent

    # Create model
    if algorithm == 'dsrl_sac':
        model = SAC(
            "MlpPolicy",
            env,
            learning_rate=dsrl.actor_lr,
            buffer_size=dsrl.buffer_size,
            learning_starts=1,
            batch_size=dsrl.batch_size,
            tau=dsrl.tau,
            gamma=dsrl.gamma,
            train_freq=dsrl.train_freq,
            gradient_steps=dsrl.utd,
            ent_coef=ent_coef,
            target_update_interval=1,
            target_entropy=target_entropy,
            verbose=1,
            policy_kwargs=policy_kwargs,
            tensorboard_log=os.path.join(output_dir, "tb_logs"),
        )
    elif algorithm == 'dsrl_na':
        from stable_baselines3 import DSRL

        model = DSRL(
            "MlpPolicy",
            env,
            learning_rate=dsrl.actor_lr,
            buffer_size=dsrl.buffer_size,
            learning_starts=1,
            batch_size=dsrl.batch_size,
            tau=dsrl.tau,
            gamma=dsrl.gamma,
            train_freq=dsrl.train_freq,
            gradient_steps=dsrl.utd,
            ent_coef=ent_coef,
            target_update_interval=1,
            target_entropy=target_entropy,
            verbose=1,
            policy_kwargs=policy_kwargs,
            tensorboard_log=os.path.join(output_dir, "tb_logs"),
            diffusion_policy=base_policy,
            diffusion_act_dim=(cfg.act_steps, cfg.action_dim),
            noise_critic_grad_steps=dsrl.noise_critic_grad_steps,
            critic_backup_combine_type=dsrl.critic_backup_combine_type,
        )
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")

    log.info(f"{algorithm} created: net_arch={net_arch}, n_critics={dsrl.n_critics}")

    # Max steps per episode (in action chunks)
    max_episode_steps = cfg.env.get('max_episode_steps', cfg.get('max_steps', 300))
    max_steps = int(max_episode_steps / cfg.act_steps)

    # Eval callback
    logging_cb = LoggingCallback(
        eval_env=eval_env,
        eval_freq=dsrl.eval_freq,
        eval_episodes=int(dsrl.n_eval_episodes / n_eval_envs),
        act_steps=cfg.act_steps,
        max_steps=max_steps,
        num_train_env=n_envs,
        num_eval_env=n_eval_envs,
        reward_offset=cfg.env.get('reward_offset', 0),
        algorithm=algorithm,
        use_wandb=cfg.use_wandb,
        save_path=output_dir,
    )

    # Initial eval before training
    logging_cb.model = model  # needed for save
    logging_cb._evaluate(model, deterministic=False)
    logging_cb.log_count += 1

    # Seed replay buffer with base policy rollouts
    if dsrl.init_rollout_steps > 0:
        if algorithm == 'dsrl_sac':
            collect_rollouts_dsrl_sac(model, env, dsrl.init_rollout_steps, dsrl.action_magnitude)
        elif algorithm == 'dsrl_na':
            collect_rollouts_dsrl_na(model, env, dsrl.init_rollout_steps, base_policy, cfg)
        logging_cb.set_timesteps(dsrl.init_rollout_steps * n_envs)

    # Checkpoint callback
    checkpoint_cb = CheckpointCallback(
        save_freq=dsrl.save_freq,
        save_path=os.path.join(output_dir, "checkpoints"),
        name_prefix="dsrl",
    )

    # Train
    log.info(f"Starting {algorithm} training for {dsrl.total_timesteps} timesteps...")
    model.learn(
        total_timesteps=dsrl.total_timesteps,
        callback=[checkpoint_cb, logging_cb],
    )

    # Save final model
    model.save(os.path.join(output_dir, "final_model"))
    save_config(cfg, os.path.join(output_dir, "config.yaml"))

    log.info(f"Training complete. Model saved to {output_dir}")

    env.close()
    eval_env.close()
    if cfg.use_wandb:
        wandb.finish()


if __name__ == "__main__":
    main()
