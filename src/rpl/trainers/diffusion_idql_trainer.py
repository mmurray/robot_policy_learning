import os
import pickle
import einops
import numpy as np
import torch
import logging
import wandb
from collections import deque
from torch.utils.tensorboard import SummaryWriter

from rpl.trainers.base_trainer import BaseTrainer
from rpl.utils.scheduler_utils import CosineAnnealingWarmupRestarts
from rpl.utils.runtime_utils import Timer

log = logging.getLogger(__name__)


class IDQLTrainer(BaseTrainer):
    """
    Optimized Implicit Diffusion Q-Learning (IDQL) Trainer with TensorBoard support
    """

    def __init__(self, agent, gamma, buffer_size, critic_tau,
                 actor_lr, actor_weight_decay, actor_lr_scheduler,
                 critic_lr, critic_weight_decay, critic_lr_scheduler,
                 num_train_iters, num_critic_warmup_iters, batch_size,
                 num_steps, act_steps,
                 obs_keys=None,
                 sparse_reward=False,
                 max_grad_norm=None,
                 scale_reward_factor=1.0,
                 use_expectile_exploration=False,
                 replay_ratio=1,
                 eval_deterministic=False,
                 use_tensorboard=True,
                 tensorboard_log_dir=None,
                 # NEW: Takeover terminal state option
                 takeover_terminal_state=False,
                 **kwargs):
        super().__init__(**kwargs)

        self.gamma = gamma
        self.critic_tau = critic_tau
        self.batch_size = batch_size
        self.buffer_size = buffer_size
        self.scale_reward_factor = scale_reward_factor
        self.replay_ratio = replay_ratio
        self.eval_deterministic = eval_deterministic
        self.use_expectile_exploration = use_expectile_exploration
        self.num_critic_warmup_iters = num_critic_warmup_iters
        self.max_grad_norm = max_grad_norm
        self.num_train_iters = num_train_iters
        self.num_steps = num_steps
        self.act_steps = act_steps
        self.sparse_reward = sparse_reward
        self.itr = 0
        
        # NEW: Takeover terminal state configuration
        self.takeover_terminal_state = takeover_terminal_state
        
        # Set default observation keys if not provided
        self.obs_keys = obs_keys if obs_keys is not None else ["state"]

        if agent is None:
            raise ValueError("Agent parameter is required for IDQLTrainer")
            
        self.agent = agent

        # TensorBoard setup
        self.use_tensorboard = use_tensorboard
        self.tensorboard_writer = None
        if self.use_tensorboard:
            if tensorboard_log_dir is None:
                tensorboard_log_dir = os.path.join("runs", f"idql_experiment_{self.itr}")
            self.tensorboard_writer = SummaryWriter(log_dir=tensorboard_log_dir)
            log.info(f"TensorBoard logging enabled. Log directory: {tensorboard_log_dir}")

        # Optimizers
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

        self.critic_q_optimizer = torch.optim.AdamW(
            self.agent.model.critic_q.parameters(),
            lr=critic_lr,
            weight_decay=critic_weight_decay,
        )
        self.critic_q_lr_scheduler = CosineAnnealingWarmupRestarts(
            self.critic_q_optimizer,
            first_cycle_steps=critic_lr_scheduler.first_cycle_steps,
            cycle_mult=1.0,
            max_lr=critic_lr,
            min_lr=critic_lr_scheduler.min_lr,
            warmup_steps=critic_lr_scheduler.warmup_steps,
            gamma=1.0,
        )

        self.critic_v_optimizer = torch.optim.AdamW(
            self.agent.model.critic_v.parameters(),
            lr=critic_lr,
            weight_decay=critic_weight_decay,
        )
        self.critic_v_lr_scheduler = CosineAnnealingWarmupRestarts(
            self.critic_v_optimizer,
            first_cycle_steps=critic_lr_scheduler.first_cycle_steps,
            cycle_mult=1.0,
            max_lr=critic_lr,
            min_lr=critic_lr_scheduler.min_lr,
            warmup_steps=critic_lr_scheduler.warmup_steps,
            gamma=1.0,
        )

        # Pre-allocate numpy arrays for faster rollout collection
        # This avoids expensive deque operations during rollouts
        self._rollout_obs = {key: [] for key in self.obs_keys}
        self._rollout_next_obs = {key: [] for key in self.obs_keys}
        self._rollout_actions = []
        self._rollout_rewards = []
        self._rollout_terminated = []
        self._rollout_truncated = []  # Store truncation info for later processing
        # NEW: Store takeover information
        self._rollout_takeovers = []
        
        # Actual replay buffers - one for each observation key
        self.obs_buffers = {key: deque(maxlen=buffer_size) for key in self.obs_keys}
        self.next_obs_buffers = {key: deque(maxlen=buffer_size) for key in self.obs_keys}
        self.action_buffer = deque(maxlen=buffer_size)
        self.reward_buffer = deque(maxlen=buffer_size)
        self.terminated_buffer = deque(maxlen=buffer_size)

    def _extract_obs_dict(self, obs_dict):
        """Extract only the observation keys we care about - optimized version"""
        if len(self.obs_keys) == 1 and self.obs_keys[0] in obs_dict:
            # Fast path for single observation key
            return {self.obs_keys[0]: obs_dict[self.obs_keys[0]]}
        return {key: obs_dict[key] for key in self.obs_keys if key in obs_dict}

    def _add_to_buffer_batch(self):
        """Add collected rollout data to replay buffers in batch - much faster than individual appends"""
        if not self._rollout_actions:
            return
            
        # Process truncation corrections only once at the end
        for step_idx, truncation_data in enumerate(self._rollout_truncated):
            if truncation_data is not None:
                truncated, info = truncation_data
                for key in self.obs_keys:
                    if key in self._rollout_next_obs and step_idx < len(self._rollout_next_obs[key]):
                        next_obs_step = self._rollout_next_obs[key][step_idx]
                        # Apply final_obs corrections
                        for i in range(self.num_envs):
                            if truncated[i] and key in info[i]["final_obs"]:
                                next_obs_step[i] = info[i]["final_obs"][key]
        
        # NEW: Process takeover terminal states
        terminated_array = np.array(self._rollout_terminated)
        if self.takeover_terminal_state and self._rollout_takeovers:
            takeovers_array = np.array(self._rollout_takeovers)
            # Add takeover as terminal state: if takeover happens, mark as terminated
            # This prevents reward propagation from post-takeover to pre-takeover transitions
            terminated_array = terminated_array | takeovers_array
            
            if np.any(takeovers_array):
                log.debug(f"Applied takeover terminal states: {np.sum(takeovers_array)} takeovers converted to terminal states")
            
        # Convert lists to numpy arrays once and add to buffers
        for key in self.obs_keys:
            if self._rollout_obs[key]:
                obs_array = np.array(self._rollout_obs[key])
                next_obs_array = np.array(self._rollout_next_obs[key])
                
                # Add to buffer as individual arrays (still faster than step-by-step)
                for i in range(len(obs_array)):
                    self.obs_buffers[key].append(obs_array[i])
                    self.next_obs_buffers[key].append(next_obs_array[i])
        
        actions_array = np.array(self._rollout_actions)
        rewards_array = np.array(self._rollout_rewards)
        
        for i in range(len(actions_array)):
            self.action_buffer.append(actions_array[i])
            self.reward_buffer.append(rewards_array[i])
            self.terminated_buffer.append(terminated_array[i])  # Use modified terminated_array
        
        # Clear rollout storage
        for key in self.obs_keys:
            self._rollout_obs[key].clear()
            self._rollout_next_obs[key].clear()
        self._rollout_actions.clear()
        self._rollout_rewards.clear()
        self._rollout_terminated.clear()
        self._rollout_truncated.clear()
        self._rollout_takeovers.clear()  # NEW: Clear takeover storage

    def _log_to_tensorboard(self, metrics, step, is_eval=False):
        """Log metrics to TensorBoard"""
        if not self.use_tensorboard or self.tensorboard_writer is None:
            return
            
        prefix = "eval/" if is_eval else "train/"
        
        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                self.tensorboard_writer.add_scalar(f"{prefix}{key}", value, step)
        

        # Flush to ensure immediate writing
        self.tensorboard_writer.flush()

    def train(self):
        self.agent.model.cuda()
        timer = Timer()
        run_results = []
        cnt_train_step = 0
        last_iter_eval = False
        done_venv = np.zeros((1, self.num_envs))

        while self.itr < self.num_train_iters:
            eval_mode = self.itr > 0 and self.itr % self.val_freq == 0
            print(f"eval: {eval_mode}")
            self.agent.model.eval() if eval_mode else self.agent.model.train()

            firsts_trajs = np.zeros((self.num_steps + 1, self.num_envs))
            prev_obs_venv = self.reset_env_all() if self.reset_at_iteration or eval_mode else None
            
            if prev_obs_venv is not None:
                firsts_trajs[0] = 1
                # Extract only the observation keys we care about
                prev_obs_venv = self._extract_obs_dict(prev_obs_venv)
                self.agent.reset(prev_obs_venv)
            else:
                firsts_trajs[0] = done_venv
                prev_obs_venv = self.prev_obs_venv

            reward_trajs = np.zeros((self.num_steps, self.num_envs))

            # Clear rollout storage at start of each iteration
            for key in self.obs_keys:
                self._rollout_obs[key].clear()
                self._rollout_next_obs[key].clear()
            self._rollout_actions.clear()
            self._rollout_rewards.clear()
            self._rollout_terminated.clear()
            self._rollout_truncated.clear()
            self._rollout_takeovers.clear()  # NEW: Clear takeover storage

            # Track which environments are still active
            active_envs = np.ones(self.num_envs, dtype=bool)

            # NEW: Track takeover statistics for logging
            total_takeovers = 0

            for step in range(self.num_steps):
                # Early termination if all environments are done
                if not np.any(active_envs):
                    log.info(f"Early stopping at step {step} - all environments completed episodes")
                    break
                with torch.no_grad():
                    output = self.agent.act(
                        observation=prev_obs_venv,
                        eval_mode=eval_mode,
                        use_expectile_exploration=self.use_expectile_exploration,
                    )
                    samples = output['actions']
                    
                    # NEW: Extract takeover information if available
                    takeovers = output.get('takeovers', np.zeros(self.num_envs))
                    if isinstance(takeovers, torch.Tensor):
                        takeovers = takeovers.cpu().numpy()
                    takeovers = takeovers.astype(bool)
                    
                actions = samples[:, :self.act_steps]
                obs, rewards, terminated, truncated, info = self.venv.step(actions)
                terminated = np.array(terminated)
                truncated = np.array(truncated) 
                rewards = np.array(rewards)
                done_venv = np.array(terminated) | np.array(truncated)
                reward_trajs[step] = rewards
                firsts_trajs[step + 1] = done_venv

                # Update active environments - mark as inactive when episodes complete
                active_envs = active_envs & ~done_venv

                # Extract only the observation keys we care about
                obs_filtered = self._extract_obs_dict(obs)

                if not eval_mode:
                    # ULTRA-FAST data collection - minimal processing
                    # Skip complex observation processing during rollouts
                    # We can handle truncation during buffer conversion if needed
                    
                    # Store raw data with minimal processing
                    for key in self.obs_keys:
                        if key in prev_obs_venv and key in obs_filtered:
                            self._rollout_obs[key].append(prev_obs_venv[key])
                            self._rollout_next_obs[key].append(obs_filtered[key])
                    
                    self._rollout_actions.append(actions)
                    self._rollout_rewards.append(rewards * self.scale_reward_factor)
                    self._rollout_terminated.append(terminated)
                    
                    # NEW: Store takeover information
                    self._rollout_takeovers.append(takeovers)
                    total_takeovers += np.sum(takeovers)
                    
                    # Store truncation info for later processing if needed
                    if np.any(truncated):
                        self._rollout_truncated.append((truncated.copy(), info.copy()))
                    else:
                        self._rollout_truncated.append(None)

                # Update previous observation
                prev_obs_venv = obs_filtered
                self.prev_obs_venv = prev_obs_venv
                cnt_train_step += self.num_envs * self.act_steps if not eval_mode else 0

            # Add collected rollout data to buffers in batch (much faster)
            if not eval_mode:
                self._add_to_buffer_batch()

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
                episode_reward = np.array([np.sum(traj) for traj in reward_trajs_split])

                if self.sparse_reward:
                    episode_best_reward = episode_reward
                else:
                    episode_best_reward = np.array([
                        np.max(traj) / self.act_steps for traj in reward_trajs_split
                    ])
                avg_episode_reward = np.mean(episode_reward)
                avg_best_reward = np.mean(episode_best_reward)
                success_rate = np.mean(
                    episode_best_reward >= self.best_reward_threshold_for_success
                )
            else:
                avg_episode_reward = 0
                avg_best_reward = 0
                success_rate = 0
                num_episode_finished = 0
                log.info("[WARNING] No episode completed within the iteration!")

            # Training (this part stays mostly the same)
            if not eval_mode and len(self.action_buffer) > 0:
                # Prepare observation dictionaries for training
                obs_dict = {}
                next_obs_dict = {}
                
                for key in self.obs_keys:
                    if key in self.obs_buffers and len(self.obs_buffers[key]) > 0:
                        # Reshape observations: (steps, envs, ...) -> (steps*envs, ...)
                        obs_array = np.array(self.obs_buffers[key])
                        next_obs_array = np.array(self.next_obs_buffers[key])
                        
                        if obs_array.ndim > 2:  # Multi-dimensional observations (e.g., images)
                            obs_dict[key] = einops.rearrange(obs_array, "s e ... -> (s e) ...")
                            next_obs_dict[key] = einops.rearrange(next_obs_array, "s e ... -> (s e) ...")
                        else:  # 1D or 2D observations
                            obs_dict[key] = einops.rearrange(obs_array, "s e d -> (s e) d")
                            next_obs_dict[key] = einops.rearrange(next_obs_array, "s e d -> (s e) d")

                actions = einops.rearrange(np.array(self.action_buffer), "s e h d -> (s e) h d")
                rewards = np.array(self.reward_buffer).reshape(-1)
                dones = np.array(self.terminated_buffer).reshape(-1)

                # Ensure all observation keys have the same number of samples
                if obs_dict:
                    sample_count = len(list(obs_dict.values())[0])
                    num_batches = int(sample_count * self.replay_ratio / self.batch_size)
                    
                    for _ in range(num_batches):
                        idxs = np.random.choice(sample_count, self.batch_size)
                        
                        # Create batched observation dictionaries
                        obs_b = {key: torch.from_numpy(obs_dict[key][idxs]).float().to(self.device) 
                                for key in obs_dict}
                        next_obs_b = {key: torch.from_numpy(next_obs_dict[key][idxs]).float().to(self.device) 
                                     for key in next_obs_dict}
                        
                        actions_b = torch.from_numpy(actions[idxs]).float().to(self.device)
                        reward_b = torch.from_numpy(rewards[idxs]).float().to(self.device)
                        done_b = torch.from_numpy(dones[idxs]).float().to(self.device)

                        # Critic V loss
                        loss_v = self.agent.model.loss_critic_v(obs_b, actions_b)
                        self.critic_v_optimizer.zero_grad()
                        loss_v.backward()
                        self.critic_v_optimizer.step()

                        # Critic Q loss
                        loss_q = self.agent.model.loss_critic_q(
                            obs_b, next_obs_b,
                            actions_b, reward_b, done_b, self.gamma,
                        )
                        self.critic_q_optimizer.zero_grad()
                        loss_q.backward()
                        self.critic_q_optimizer.step()

                        # Update target critic
                        self.agent.model.update_target_critic(self.critic_tau)
                        
                        # Actor loss
                        loss_actor = self.agent.model.loss(actions_b, obs_b)
                        self.actor_optimizer.zero_grad()
                        loss_actor.backward()
                        if self.itr >= self.num_critic_warmup_iters:
                            if self.max_grad_norm is not None:
                                torch.nn.utils.clip_grad_norm_(self.agent.model.actor.parameters(), self.max_grad_norm)
                            self.actor_optimizer.step()

            self.actor_lr_scheduler.step()
            self.critic_q_lr_scheduler.step()
            self.critic_v_lr_scheduler.step()

            if self.itr % self.save_model_freq == 0 or self.itr == self.num_train_iters - 1:
                self.save_checkpoint(self.agent.model, self.itr)

            if self.itr % self.log_freq == 0:
                print(self.agent.get_classification_metrics())
                time = timer()
                if eval_mode:
                    log.info(
                        f"eval: success rate {success_rate:8.4f} | avg episode reward {avg_episode_reward:8.4f} | avg best reward {avg_best_reward:8.4f}"
                    )
                    
                    # Log to wandb
                    if self.use_wandb:
                        wandb.log({
                            "success rate - eval": success_rate,
                            "avg episode reward - eval": avg_episode_reward,
                            "avg best reward - eval": avg_best_reward,
                            "num episode - eval": num_episode_finished,
                        }, step=self.itr, commit=False)
                    
                    # Log to TensorBoard
                    eval_metrics = {
                        "success_rate": success_rate,
                        "avg_episode_reward": avg_episode_reward,
                        "avg_best_reward": avg_best_reward,
                        "num_episodes": num_episode_finished,
                    }
                    self._log_to_tensorboard(eval_metrics, self.itr, is_eval=True)
                    
                else:
                    log.info(
                        f"{self.itr}: step {cnt_train_step:8d} | loss actor {loss_actor:.4f} | reward {avg_episode_reward:.4f} | takeovers {total_takeovers} | t:{time:.2f}"
                    )
                    
                    # Log to wandb
                    if self.use_wandb:
                        wandb.log({
                            "total env step": cnt_train_step,
                            "loss - actor": loss_actor,
                            "loss - critic v": loss_v,
                            "loss - critic q": loss_q,
                            "avg episode reward - train": avg_episode_reward,
                            "num episode - train": num_episode_finished,
                            "takeovers - train": total_takeovers,
                        }, step=self.itr)
                    
                    # Log to TensorBoard
                    train_metrics = {
                        "total_env_step": cnt_train_step,
                        "loss_actor": loss_actor.item() if hasattr(loss_actor, 'item') else loss_actor,
                        "loss_critic_v": loss_v.item() if hasattr(loss_v, 'item') else loss_v,
                        "loss_critic_q": loss_q.item() if hasattr(loss_q, 'item') else loss_q,
                        "avg_episode_reward": avg_episode_reward,
                        "num_episodes": num_episode_finished,
                        "takeovers": total_takeovers,
                        "time_per_iteration": time,
                    }
                    self._log_to_tensorboard(train_metrics, self.itr, is_eval=False)

            self.itr += 1

        # Close TensorBoard writer when training is complete
        if self.use_tensorboard and self.tensorboard_writer is not None:
            self.tensorboard_writer.close()
            log.info("TensorBoard logging completed and writer closed.")