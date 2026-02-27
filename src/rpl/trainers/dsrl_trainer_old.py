"""
DSRL Trainer: Finetuning diffusion policies via noise-space RL.

The frozen diffusion policy converts noise → actions. A SAC-style
actor-critic learns in noise space. The replay buffer stores
(obs, noise, reward, next_obs, done) transitions.

Reference: https://arxiv.org/abs/2410.02169
"""

import os
import pickle
import logging
import numpy as np
import torch
import wandb
from collections import deque
from torch.utils.tensorboard import SummaryWriter
from rpl.trainers.base_trainer import BaseTrainer
from rpl.utils.scheduler_utils import CosineAnnealingWarmupRestarts
from rpl.utils.runtime_utils import Timer

log = logging.getLogger(__name__)


def compute_grad_norm(parameters, norm_type=2):
    parameters = [p for p in parameters if p.grad is not None]
    if len(parameters) == 0:
        return 0.0
    device = parameters[0].grad.device
    total_norm = torch.norm(
        torch.stack([torch.norm(p.grad.detach(), norm_type).to(device) for p in parameters]),
        norm_type
    )
    return total_norm.item()


class DSRLTrainer(BaseTrainer):
    """
    DSRL trainer: SAC-style RL in the noise space of a frozen diffusion policy.
    """

    def __init__(
        self,
        gamma,
        num_train_iters,
        num_steps,
        num_cond_steps,
        actor_lr,
        actor_weight_decay,
        actor_lr_scheduler,
        critic_lr,
        critic_weight_decay,
        critic_lr_scheduler,
        alpha_lr,
        init_temperature,
        target_entropy,
        target_ema_rate,
        critic_num_update,
        buffer_size,
        n_eval_episode,
        n_explore_steps,
        act_steps,
        obs_dim,
        action_dim,
        batch_size,
        init_rollout_steps=500,
        action_magnitude=1.5,
        max_grad_norm=None,
        sparse_reward=False,
        scale_reward_factor=1,
        use_tensorboard=True,
        tensorboard_log_dir=None,
        agent=None,
        **kwargs,
    ):
        super().__init__(**kwargs)

        if agent is None:
            raise ValueError("Agent parameter is required for DSRLTrainer")

        self.agent = agent
        self.gamma = gamma
        self.num_train_iters = num_train_iters
        self.num_steps = num_steps
        self.num_cond_steps = num_cond_steps
        self.act_steps = act_steps
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.batch_size = batch_size
        self.init_rollout_steps = init_rollout_steps
        self.action_magnitude = action_magnitude
        self.scale_reward_factor = scale_reward_factor
        self.max_grad_norm = max_grad_norm
        self.sparse_reward = sparse_reward
        self.itr = 0

        # Noise dimension = horizon_steps * action_dim
        self.noise_dim = self.horizon_steps * action_dim

        # Tensorboard
        self.use_tensorboard = use_tensorboard
        self.tensorboard_writer = None
        if self.use_tensorboard:
            if tensorboard_log_dir is None:
                tensorboard_log_dir = os.path.join("runs", f"dsrl_experiment_{self.itr}")
            self.tensorboard_writer = SummaryWriter(log_dir=tensorboard_log_dir)
            log.info(f"TensorBoard logging enabled. Log directory: {tensorboard_log_dir}")

        # RLPD-style params
        self.target_ema_rate = target_ema_rate
        self.critic_num_update = critic_num_update
        self.buffer_size = buffer_size
        self.n_eval_episode = n_eval_episode
        self.n_explore_steps = n_explore_steps

        # Optimizer for actor (noise actor only, base policy is frozen)
        self.actor_optimizer = torch.optim.AdamW(
            self.agent.model.actor.parameters(),
            lr=actor_lr,
            weight_decay=actor_weight_decay,
        )
        self.actor_lr_scheduler = CosineAnnealingWarmupRestarts(
            self.actor_optimizer,
            first_cycle_steps=actor_lr_scheduler.first_cycle_steps,
            cycle_mult=1.0,
            max_lr=actor_lr,
            min_lr=actor_lr_scheduler.min_lr,
            warmup_steps=actor_lr_scheduler.warmup_steps,
            gamma=1.0,
        )

        # Optimizer for critics
        self.critic_optimizer = torch.optim.AdamW(
            self.agent.model.ensemble_params.values(),
            lr=critic_lr,
            weight_decay=critic_weight_decay,
        )
        self.critic_lr_scheduler = CosineAnnealingWarmupRestarts(
            self.critic_optimizer,
            first_cycle_steps=critic_lr_scheduler.first_cycle_steps,
            cycle_mult=1.0,
            max_lr=critic_lr,
            min_lr=critic_lr_scheduler.min_lr,
            warmup_steps=critic_lr_scheduler.warmup_steps,
            gamma=1.0,
        )

        # Temperature for SAC entropy regularization
        self.log_alpha = torch.tensor(np.log(init_temperature)).to(self.device)
        self.log_alpha.requires_grad = True
        self.target_entropy = target_entropy
        self.log_alpha_optimizer = torch.optim.Adam(
            [self.log_alpha],
            lr=alpha_lr,
        )

    def _log_to_tensorboard(self, metrics, step, is_eval=False):
        if not self.use_tensorboard or self.tensorboard_writer is None:
            return
        prefix = "eval/" if is_eval else "train/"
        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                self.tensorboard_writer.add_scalar(f"{prefix}{key}", value, step)
        self.tensorboard_writer.flush()

    def _collect_base_policy_rollouts(self, obs_buffer, next_obs_buffer, noise_buffer,
                                       reward_buffer, terminated_buffer):
        """Seed replay buffer with rollouts from the base diffusion policy (zero noise)."""
        log.info(f"Collecting {self.init_rollout_steps} base policy rollout steps...")
        prev_obs_venv = self.reset_env_all()

        cond = {}
        if "desired_goal" in prev_obs_venv:
            cond["desired_goal"] = prev_obs_venv["desired_goal"]
            cond["achieved_goal"] = prev_obs_venv["achieved_goal"]
            cond["observation"] = prev_obs_venv["observation"]
            cond["state"] = np.concatenate([cond["observation"], cond["desired_goal"]], axis=-1)
        else:
            cond["state"] = prev_obs_venv["state"]
        prev_obs_venv = cond

        for step in range(self.init_rollout_steps):
            # Use zero noise (base policy behavior)
            noise = np.zeros((self.num_envs, self.noise_dim), dtype=np.float32)

            # Convert obs to tensor and get actions from frozen diffusion
            obs_tensor = {k: torch.tensor(v, device=self.device, dtype=torch.float32)
                         for k, v in prev_obs_venv.items()}
            noise_tensor = torch.tensor(noise, device=self.device, dtype=torch.float32)
            noise_reshaped = noise_tensor.view(-1, self.horizon_steps, self.action_dim)

            with torch.no_grad():
                actions = self.agent.model.base_policy(
                    obs_tensor, deterministic=True, initial_noise=noise_reshaped
                )
            action_venv = actions.cpu().numpy()[:, :self.act_steps]

            obs_venv, reward_venv, terminated_venv, truncated_venv, info_venv = self.venv.step(action_venv)
            done_venv = terminated_venv | truncated_venv

            cond = {}
            if "desired_goal" in obs_venv:
                cond["desired_goal"] = obs_venv["desired_goal"]
                cond["achieved_goal"] = obs_venv["achieved_goal"]
                cond["observation"] = obs_venv["observation"]
                cond["state"] = np.concatenate([cond["observation"], cond["desired_goal"]], axis=-1)
            else:
                cond["state"] = obs_venv["state"]
            obs_venv = cond

            for i in range(self.num_envs):
                next_obs = info_venv[i]["final_obs"]["state"] if done_venv[i] else obs_venv["state"][i]
                obs_buffer.append(prev_obs_venv["state"][i])
                next_obs_buffer.append(next_obs)
                noise_buffer.append(noise[i])
                reward_buffer.append((reward_venv[i] * self.scale_reward_factor).item())
                terminated_buffer.append(done_venv[i])

            prev_obs_venv = obs_venv

        log.info(f"Collected {len(obs_buffer)} transitions from base policy.")

    def train(self):
        self.agent.model.cuda()
        timer = Timer()
        run_results = []
        cnt_train_step = 0
        done_venv = np.zeros((1, self.num_envs))

        # Replay buffers for (obs, noise, reward, next_obs, done)
        obs_buffer = deque(maxlen=self.buffer_size)
        next_obs_buffer = deque(maxlen=self.buffer_size)
        noise_buffer = deque(maxlen=self.buffer_size)
        reward_buffer = deque(maxlen=self.buffer_size)
        terminated_buffer = deque(maxlen=self.buffer_size)

        # Seed replay buffer with base policy rollouts
        if self.init_rollout_steps > 0:
            self._collect_base_policy_rollouts(
                obs_buffer, next_obs_buffer, noise_buffer,
                reward_buffer, terminated_buffer
            )

        try:
            while self.itr < self.num_train_iters:
                if self.itr % 100 == 0:
                    log.info(f"Iteration {self.itr} of {self.num_train_iters}")

                options_venv = [{} for _ in range(self.num_envs)]

                eval_mode = (
                    self.itr % self.val_freq == 0
                    and self.itr >= self.n_explore_steps
                ) or self.itr == 0

                # Use more steps during eval to complete enough episodes for a meaningful signal
                n_steps = self.num_steps * self.n_eval_episode if eval_mode else self.num_steps
                self.agent.model.actor.eval() if eval_mode else self.agent.model.actor.train()

                firsts_trajs = np.zeros((n_steps + 1, self.num_envs))
                if self.reset_at_iteration or eval_mode or self.itr == 0:
                    prev_obs_venv = self.reset_env_all(options_venv=options_venv)
                    cond = {}
                    if "desired_goal" in prev_obs_venv:
                        cond["desired_goal"] = prev_obs_venv["desired_goal"]
                        cond["achieved_goal"] = prev_obs_venv["achieved_goal"]
                        cond["observation"] = prev_obs_venv["observation"]
                        cond["state"] = np.concatenate([cond["observation"], cond["desired_goal"]], axis=-1)
                    else:
                        cond["state"] = prev_obs_venv["state"]
                    prev_obs_venv = cond
                    firsts_trajs[0] = 1
                else:
                    firsts_trajs[0] = done_venv

                reward_trajs = np.zeros((n_steps, self.num_envs))
                terminated_trajs = np.zeros((n_steps, self.num_envs))

                if eval_mode:
                    finished_envs = np.zeros(self.num_envs, dtype=bool)
                cnt_episode = 0

                for step in range(n_steps):
                    # Convert obs to tensor
                    obs_tensor = {k: torch.tensor(v, device=self.device, dtype=torch.float32)
                                 for k, v in prev_obs_venv.items()}

                    if eval_mode:
                        active_envs = ~finished_envs
                        if not np.any(active_envs):
                            break

                        noise_venv = np.zeros((self.num_envs, self.noise_dim), dtype=np.float32)
                        if self.itr >= self.n_explore_steps:
                            with torch.no_grad():
                                active_obs = {k: v[active_envs] for k, v in obs_tensor.items()}
                                active_noise = self.agent.model.sample_noise(
                                    active_obs, deterministic=True
                                )
                                noise_venv[active_envs] = active_noise.cpu().numpy()
                    else:
                        if self.itr < self.n_explore_steps:
                            # Random noise exploration
                            noise_venv = np.random.randn(
                                self.num_envs, self.noise_dim
                            ).astype(np.float32)
                            noise_venv = np.clip(noise_venv, -self.action_magnitude, self.action_magnitude)
                        else:
                            with torch.no_grad():
                                noise_out = self.agent.model.sample_noise(
                                    obs_tensor, deterministic=False
                                )
                                noise_venv = noise_out.cpu().numpy()

                    # Convert noise → actions via frozen diffusion
                    noise_tensor = torch.tensor(noise_venv, device=self.device, dtype=torch.float32)
                    noise_reshaped = noise_tensor.view(-1, self.horizon_steps, self.action_dim)
                    with torch.no_grad():
                        actions = self.agent.model.base_policy(
                            obs_tensor, deterministic=True, initial_noise=noise_reshaped
                        )
                    action_venv = actions.cpu().numpy()[:, :self.act_steps]

                    obs_venv, reward_venv, terminated_venv, truncated_venv, info_venv = self.venv.step(action_venv)
                    done_venv = terminated_venv | truncated_venv
                    reward_trajs[step] = reward_venv
                    firsts_trajs[step + 1] = done_venv

                    cond = {}
                    if "desired_goal" in obs_venv:
                        cond["desired_goal"] = obs_venv["desired_goal"]
                        cond["achieved_goal"] = obs_venv["achieved_goal"]
                        cond["observation"] = obs_venv["observation"]
                        cond["state"] = np.concatenate([cond["observation"], cond["desired_goal"]], axis=-1)
                    else:
                        cond["state"] = obs_venv["state"]
                    obs_venv = cond

                    if eval_mode:
                        finished_envs |= done_venv

                    # Store transitions in replay buffer
                    if not eval_mode:
                        for i in range(self.num_envs):
                            next_obs = info_venv[i]["final_obs"]["state"] if done_venv[i] else obs_venv["state"][i]
                            obs_buffer.append(prev_obs_venv["state"][i])
                            next_obs_buffer.append(next_obs)
                            noise_buffer.append(noise_venv[i])
                            reward_buffer.append((reward_venv[i] * self.scale_reward_factor).item())
                            terminated_buffer.append(done_venv[i])

                    prev_obs_venv = obs_venv
                    cnt_train_step += self.num_envs * self.act_steps if not eval_mode else 0

                    # Count full episodes
                    for env_ind in range(self.num_envs):
                        if done_venv[env_ind]:
                            env_steps = np.where(firsts_trajs[:, env_ind] == 1)[0]
                            if len(env_steps) >= 2 and (env_steps[-1] - env_steps[-2]) > 1:
                                cnt_episode += 1
                    if eval_mode and cnt_episode >= self.n_eval_episode:
                        break

                # Handle truncated episodes at the last step
                for env_ind in range(self.num_envs):
                    if firsts_trajs[-1, env_ind] == 0 and done_venv[env_ind]:
                        firsts_trajs[-1, env_ind] = 1

                # Summarize episode reward
                episodes_start_end = []
                for env_ind in range(self.num_envs):
                    env_steps = np.where(firsts_trajs[:, env_ind] == 1)[0]
                    for i in range(len(env_steps) - 1):
                        start = env_steps[i]
                        end = env_steps[i + 1]
                        if end - start > 1:
                            episodes_start_end.append((env_ind, start, end - 1))

                if len(episodes_start_end) > 0:
                    reward_trajs_split = [
                        reward_trajs[start:end + 1, env_ind]
                        for env_ind, start, end in episodes_start_end
                    ]
                    num_episode_finished = len(reward_trajs_split)
                    episode_reward = np.array(
                        [np.sum(rt) for rt in reward_trajs_split]
                    )
                    if self.sparse_reward:
                        episode_best_reward = episode_reward
                    else:
                        episode_best_reward = np.array(
                            [np.max(rt) / self.act_steps for rt in reward_trajs_split]
                        )
                    avg_episode_reward = np.mean(episode_reward)
                    avg_best_reward = np.mean(episode_best_reward)
                    success_rate = np.mean(
                        episode_best_reward >= self.best_reward_threshold_for_success
                    )
                else:
                    episode_reward = np.array([])
                    num_episode_finished = 0
                    avg_episode_reward = 0
                    avg_best_reward = 0
                    success_rate = 0

                # Update models
                if not eval_mode and self.itr >= self.n_explore_steps and len(obs_buffer) > self.batch_size:
                    obs_array = np.array(obs_buffer)
                    next_obs_array = np.array(next_obs_buffer)
                    noise_array = np.array(noise_buffer)
                    reward_array = np.array(reward_buffer)
                    terminated_array = np.array(terminated_buffer)

                    # Critic updates (high UTD ratio)
                    for _ in range(self.critic_num_update):
                        inds = np.random.choice(len(obs_array), self.batch_size)
                        obs_b = torch.from_numpy(obs_array[inds]).float().to(self.device)
                        next_obs_b = torch.from_numpy(next_obs_array[inds]).float().to(self.device)
                        noise_b = torch.from_numpy(noise_array[inds]).float().to(self.device)
                        rewards_b = torch.from_numpy(reward_array[inds]).float().to(self.device)
                        terminated_b = torch.from_numpy(terminated_array[inds]).float().to(self.device)

                        alpha = self.log_alpha.exp().item()
                        loss_critic = self.agent.model.loss_critic(
                            {"state": obs_b},
                            {"state": next_obs_b},
                            noise_b,
                            rewards_b,
                            terminated_b,
                            self.gamma,
                            alpha,
                        )
                        self.critic_optimizer.zero_grad()
                        loss_critic.backward()
                        self.critic_optimizer.step()
                        self.agent.model.update_target_critic(self.target_ema_rate)

                    # Actor update
                    inds = np.random.choice(len(obs_array), self.batch_size)
                    obs_b = torch.from_numpy(obs_array[inds]).float().to(self.device)
                    loss_actor = self.agent.model.loss_actor(
                        {"state": obs_b},
                        alpha,
                    )
                    self.actor_optimizer.zero_grad()
                    loss_actor.backward()
                    grad_norm = compute_grad_norm(self.agent.model.actor.parameters())
                    if self.max_grad_norm is not None:
                        torch.nn.utils.clip_grad_norm_(
                            self.agent.model.actor.parameters(), self.max_grad_norm
                        )
                    self.actor_optimizer.step()

                    # Temperature update
                    self.log_alpha_optimizer.zero_grad()
                    loss_alpha = self.agent.model.loss_temperature(
                        {"state": obs_b},
                        self.log_alpha.exp(),
                        self.target_entropy,
                    )
                    loss_alpha.backward()
                    self.log_alpha_optimizer.step()

                # Update learning rate
                self.actor_lr_scheduler.step()
                self.critic_lr_scheduler.step()

                # Save model
                if self.itr % self.save_model_freq == 0 or self.itr == self.num_train_iters - 1:
                    self.save_checkpoint(self.agent.model, self.itr)

                # Logging
                run_results.append({
                    "itr": self.itr,
                    "step": cnt_train_step,
                })
                if (self.itr % self.log_freq == 0 and self.itr >= self.n_explore_steps) or self.itr == 0:
                    time = timer()
                    if eval_mode:
                        log.info(
                            f"eval: success rate {success_rate:8.4f} | avg reward {avg_episode_reward:8.4f} | avg best {avg_best_reward:8.4f}"
                        )
                        if self.use_wandb:
                            wandb.log({
                                "success rate - eval": success_rate,
                                "avg episode reward - eval": avg_episode_reward,
                                "avg best reward - eval": avg_best_reward,
                                "num episode - eval": num_episode_finished,
                            }, step=self.itr, commit=False)
                        eval_metrics = {
                            "success_rate": success_rate,
                            "avg_episode_reward": avg_episode_reward,
                            "avg_best_reward": avg_best_reward,
                            "num_episodes": num_episode_finished,
                        }
                        self._log_to_tensorboard(eval_metrics, self.itr, is_eval=True)
                        run_results[-1]["eval_success_rate"] = success_rate
                    else:
                        log.info(
                            f"{self.itr}: step {cnt_train_step:8d} | loss_actor {loss_actor:8.4f} | "
                            f"loss_critic {loss_critic:8.4f} | reward {avg_episode_reward:8.4f} | "
                            f"alpha {alpha:8.4f} | t:{time:8.4f}"
                        )
                        if self.use_wandb:
                            wandb.log({
                                "total env step": cnt_train_step,
                                "loss - actor": loss_actor,
                                "loss - critic": loss_critic,
                                "entropy coeff": alpha,
                                "avg episode reward - train": avg_episode_reward,
                                "num episode - train": num_episode_finished,
                                "actor_grad_norm": grad_norm,
                                "buffer_size": len(obs_buffer),
                            }, step=self.itr, commit=True)
                        train_metrics = {
                            "total_env_step": cnt_train_step,
                            "loss_actor": loss_actor.item() if hasattr(loss_actor, 'item') else loss_actor,
                            "loss_critic": loss_critic.item() if hasattr(loss_critic, 'item') else loss_critic,
                            "entropy_coeff": alpha,
                            "avg_episode_reward": avg_episode_reward,
                            "num_episodes": num_episode_finished,
                            "buffer_size": len(obs_buffer),
                        }
                        self._log_to_tensorboard(train_metrics, self.itr, is_eval=False)
                        run_results[-1]["train_episode_reward"] = avg_episode_reward

                    with open(self.result_path, "wb") as f:
                        pickle.dump(run_results, f)
                self.itr += 1

        except KeyboardInterrupt:
            log.info("Training interrupted by user.")
        except Exception as e:
            log.error(f"Error during training: {e}")
            raise
        finally:
            if self.use_tensorboard and self.tensorboard_writer is not None:
                self.tensorboard_writer.close()
