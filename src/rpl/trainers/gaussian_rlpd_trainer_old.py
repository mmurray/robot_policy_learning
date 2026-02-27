"""
RLPD trainer for Gaussian policy.
"""

import os
import pickle
import logging
import numpy as np
import torch
import wandb
import copy
from collections import deque
from torch.distributions import Normal, Independent, kl_divergence
from rpl.trainers.base_trainer import BaseTrainer
from rpl.utils.scheduler_utils import CosineAnnealingWarmupRestarts
from rpl.utils.runtime_utils import Timer
from rpl.utils.reward_utils import RunningRewardScaler

log = logging.getLogger(__name__)

class GaussianRLPDTrainer(BaseTrainer):
    """
    RLPD (Reinforcement Learning with Prior Data) trainer for Gaussian policy.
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
        init_temperature,
        target_entropy,
        target_ema_rate,
        critic_num_update,
        buffer_size,
        n_eval_episode,
        n_explore_steps,
        offline_dataset,
        act_steps,
        obs_dim,
        action_dim,
        batch_size,
        save_dataset=False,
        reward_scale_running=False,
        scale_reward_factor=1,
        max_grad_norm=None,
        sparse_reward=False,
        use_kl_loss=False,
        kl_coef=0.1,
        agent=None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        
        # Ensure agent is provided
        if agent is None:
            raise ValueError("Agent parameter is required for GaussianRLPDTrainer")
            
        self.agent = agent
        
        self.gamma = gamma
        self.num_train_iters = num_train_iters
        self.num_steps = num_steps
        self.num_cond_steps = num_cond_steps
        self.act_steps = act_steps
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.batch_size = batch_size
        self.reward_scale_running = reward_scale_running
        self.scale_reward_factor = scale_reward_factor
        self.max_grad_norm = max_grad_norm
        self.sparse_reward = sparse_reward
        self.force_train = False
        self.itr = 0
        
        # RLPD specific parameters
        self.target_ema_rate = target_ema_rate
        self.critic_num_update = critic_num_update
        self.buffer_size = buffer_size
        self.n_eval_episode = n_eval_episode
        self.n_explore_steps = n_explore_steps
        self.offline_dataset = offline_dataset

        print(f"Using agent model")

        # Optimizers for actor and critic
        self.actor_optimizer = torch.optim.AdamW(
            self.agent.model.network.parameters(),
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

        # Initialize temperature parameter for entropy
        self.log_alpha = torch.tensor(np.log(init_temperature)).to(self.device)
        self.log_alpha.requires_grad = True
        self.target_entropy = target_entropy
        self.log_alpha_optimizer = torch.optim.Adam(
            [self.log_alpha],
            lr=critic_lr,
        )

        if reward_scale_running:
            self.running_reward_scaler = RunningRewardScaler(self.num_envs)

        self.use_kl_loss = use_kl_loss
        self.kl_coef = kl_coef

        if self.use_kl_loss:
            # Clone frozen pretrained actor
            self.actor_pretrained = copy.deepcopy(self.agent.model.network)
            for param in self.actor_pretrained.parameters():
                param.requires_grad = False
            self.actor_pretrained.eval()
            self.actor_pretrained.to(self.device)
        
        self.save_dataset = save_dataset
        if self.save_dataset:
            import h5py
            self.dataset_path = f"{self.result_path}_dataset.hdf5"
            self.dataset_file = h5py.File(self.dataset_path, "w")
            self.dataset_episode_counter = 0

    def pretrain_critic(self, num_steps=5000):
        dataloader = torch.utils.data.DataLoader(
            self.offline_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            drop_last=True,
        )
        batch_iter = iter(dataloader)
        for step in range(num_steps):
            try:
                batch = next(batch_iter)
            except StopIteration:
                batch_iter = iter(dataloader)
                batch = next(batch_iter)

            actions, states_and_next, rewards, terminated = batch
            obs_b = states_and_next["state"].float().to(self.device)
            next_obs_b = states_and_next["next_state"].float().to(self.device)
            actions_b = actions.float().to(self.device)
            rewards_b = rewards.float().to(self.device).view(-1)
            terminated_b = terminated.float().to(self.device).view(-1)

            alpha = self.log_alpha.exp().item()
            loss_critic = self.agent.model.loss_critic(
                {"state": obs_b},
                {"state": next_obs_b},
                actions_b,
                rewards_b,
                terminated_b,
                self.gamma,
                alpha,
            )
            self.critic_optimizer.zero_grad()
            loss_critic.backward()
            self.critic_optimizer.step()
            self.agent.model.update_target_critic(tau=1.0)  # Hard update

        print(f"✅ Pretrained critic for {num_steps} steps using offline dataset.")


    def train(self):
        self.agent.model.cuda()
        timer = Timer()
        run_results = []
        cnt_train_step = 0
        done_venv = np.zeros((1, self.num_envs))

        # Initialize FIFO replay buffer for obs, action, and reward
        obs_buffer = deque(maxlen=self.buffer_size)
        next_obs_buffer = deque(maxlen=self.buffer_size)
        action_buffer = deque(maxlen=self.buffer_size)
        reward_buffer = deque(maxlen=self.buffer_size)
        terminated_buffer = deque(maxlen=self.buffer_size)

        # Load offline dataset into replay buffer
        dataloader_offline = torch.utils.data.DataLoader(
            self.offline_dataset,
            batch_size=len(self.offline_dataset),
            drop_last=False,
        )
        for batch in dataloader_offline:
            actions, states_and_next, rewards, terminated = batch
            states = states_and_next["state"]
            next_states = states_and_next["next_state"]
            obs_buffer_off = states.cpu().numpy()
            next_obs_buffer_off = next_states.cpu().numpy()
            action_buffer_off = actions.cpu().numpy()
            reward_buffer_off = rewards.cpu().numpy().flatten()
            terminated_buffer_off = terminated.cpu().numpy().flatten()
        
        # convert offline buffers to deques
        # we do this because we will append interventions to them
        obs_buffer_off = deque(obs_buffer_off.tolist(), maxlen=self.buffer_size)
        next_obs_buffer_off = deque(next_obs_buffer_off.tolist(), maxlen=self.buffer_size)
        action_buffer_off = deque(action_buffer_off.tolist(), maxlen=self.buffer_size)
        reward_buffer_off = deque(reward_buffer_off.tolist(), maxlen=self.buffer_size)
        terminated_buffer_off = deque(terminated_buffer_off.tolist(), maxlen=self.buffer_size)

        while self.itr < self.num_train_iters:
            if self.itr == 0:
                self.pretrain_critic(num_steps=5000)

            if self.itr % 1000 == 0:
                print(f"Finished training iteration {self.itr} of {self.num_train_iters}")

            options_venv = [{} for _ in range(self.num_envs)]

            eval_mode = (
                self.itr % self.val_freq == 0
                and self.itr >= self.n_explore_steps
                and not self.force_train
            )
            n_steps = self.num_steps
            self.agent.model.eval() if eval_mode else self.agent.model.train()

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
                self.agent.reset(prev_obs_venv)
            else:
                firsts_trajs[0] = done_venv

            reward_trajs = np.zeros((n_steps, self.num_envs))
            terminated_trajs = np.zeros((self.num_steps, self.num_envs))
            intervention_trajs = np.zeros((self.num_steps, self.num_envs))

            if eval_mode:
                finished_envs = np.zeros(self.num_envs, dtype=bool)

            cnt_episode = 0
            for step in range(n_steps):
                agent_reward_venv = np.zeros((self.num_envs,))

                if eval_mode:
                    active_envs = ~finished_envs
                    if not np.any(active_envs):
                        break
                    samples = np.zeros((self.num_envs, self.act_steps, self.action_dim), dtype=np.float32)
                    if self.itr < self.n_explore_steps:
                        action_venv = self.venv.action_space.sample()
                    else:
                        with torch.no_grad():
                            output = self.agent.act({k: v[active_envs] for k, v in prev_obs_venv.items()}, eval_mode=True)
                            samples[active_envs] = output["actions"]
                    action_venv = samples[:, : self.act_steps]
                else:
                    if self.itr < self.n_explore_steps:
                        action_venv = self.venv.action_space.sample()
                        takeovers = np.zeros(self.num_envs, dtype=np.float32)
                    else:
                        with torch.no_grad():
                            output = self.agent.act(prev_obs_venv, eval_mode=False)
                            samples = output["actions"]
                            interventions = output.get("interventions", np.zeros(self.num_envs, dtype=np.float32))
                            takeovers = output.get("takeovers", np.zeros(self.num_envs, dtype=np.float32))
                            if 'rewards' in output:
                                agent_reward_venv = output['rewards']
                        action_venv = samples[:, : self.act_steps]

                obs_venv, reward_venv, terminated_venv, truncated_venv, info_venv = self.venv.step(action_venv)
                reward_venv = reward_venv + agent_reward_venv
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

                if not eval_mode:
                    for i in range(self.num_envs):
                        obs_buffer.append(prev_obs_venv["state"][i])
                        next_obs = info_venv[i]["final_obs"]["state"] if truncated_venv[i] else obs_venv["state"][i]
                        next_obs_buffer.append(next_obs)
                        action_buffer.append(action_venv[i])
                        reward_buffer.append((reward_venv[i] * self.scale_reward_factor).item())
                        terminated_buffer.append(terminated_venv[i])

                        # If intervention, also add to offline buffers (a la HIL-SERL)
                        if interventions[i] == 1.0:
                            obs_buffer_off.append(prev_obs_venv["state"][i])
                            next_obs_buffer_off.append(next_obs)
                            action_buffer_off.append(action_venv[i])
                            reward_buffer_off.append(reward_venv[i])
                            terminated_buffer_off.append(terminated_venv[i])
                    # for i in range(self.num_envs):
                    #     obs_buffer.append(prev_obs_venv["state"][i])
                    #     if truncated_venv[i]:
                    #         next_obs_buffer.append(info_venv[i]["final_obs"]["state"])
                    #     else:
                    #         next_obs_buffer.append(obs_venv["state"][i])
                    #     action_buffer.append(action_venv[i])
                    # reward_buffer.extend((reward_venv * self.scale_reward_factor).tolist())
                    # terminated_buffer.extend(terminated_venv.tolist())
                prev_obs_venv = obs_venv
                cnt_train_step += self.num_envs * self.act_steps if not eval_mode else 0

                # Only count full episodes
                for env_ind in range(self.num_envs):
                    if done_venv[env_ind]:
                        env_steps = np.where(firsts_trajs[:, env_ind] == 1)[0]
                        if len(env_steps) >= 2 and (env_steps[-1] - env_steps[-2]) > 1:
                            cnt_episode += 1
                if eval_mode and cnt_episode >= self.n_eval_episode:
                    break

            # Handle episodes that end exactly at the last step due to truncation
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
                    reward_trajs[start : end + 1, env_ind]
                    for env_ind, start, end in episodes_start_end
                ]
                num_episode_finished = len(reward_trajs_split)
                episode_reward = np.array(
                    [np.sum(reward_traj) for reward_traj in reward_trajs_split]
                )
                if (
                    self.sparse_reward
                ):  # only for furniture tasks, where reward only occurs in one env step
                    episode_best_reward = episode_reward
                else:
                    episode_best_reward = np.array(
                        [
                            np.max(reward_traj) / self.act_steps
                            for reward_traj in reward_trajs_split
                        ]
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
            if not eval_mode and self.itr >= self.n_explore_steps:
                # Convert offline buffer to numpy
                obs_array_off = np.array(obs_buffer_off)
                next_obs_array_off = np.array(next_obs_buffer_off)
                action_array_off = np.array(action_buffer_off)
                reward_array_off = np.array(reward_buffer_off)
                terminated_array_off = np.array(terminated_buffer_off)

                # Update critic more frequently
                for _ in range(self.critic_num_update):
                    # Sample from OFFLINE buffer
                    inds = np.random.choice(len(obs_array_off), self.batch_size // 2)
                    obs_b_off = torch.from_numpy(obs_array_off[inds]).float().to(self.device)
                    next_obs_b_off = torch.from_numpy(next_obs_array_off[inds]).float().to(self.device)
                    actions_b_off = torch.from_numpy(action_array_off[inds]).float().to(self.device)
                    rewards_b_off = torch.from_numpy(reward_array_off[inds]).float().to(self.device)
                    terminated_b_off = torch.from_numpy(terminated_array_off[inds]).float().to(self.device)

                    # Sample from ONLINE buffer
                    inds = np.random.choice(len(obs_buffer), self.batch_size // 2)
                    obs_b_on = (
                        torch.from_numpy(np.array([obs_buffer[i] for i in inds]))
                        .float()
                        .to(self.device)
                    )
                    next_obs_b_on = (
                        torch.from_numpy(np.array([next_obs_buffer[i] for i in inds]))
                        .float()
                        .to(self.device)
                    )
                    actions_b_on = (
                        torch.from_numpy(np.array([action_buffer[i] for i in inds]))
                        .float()
                        .to(self.device)
                    )
                    rewards_b_on = (
                        torch.from_numpy(np.array([reward_buffer[i] for i in inds]))
                        .float()
                        .to(self.device)
                    )
                    terminated_b_on = (
                        torch.from_numpy(np.array([terminated_buffer[i] for i in inds]))
                        .float()
                        .to(self.device)
                    )

                    # Merge offline and online data
                    obs_b = torch.cat([obs_b_off, obs_b_on], dim=0)
                    next_obs_b = torch.cat([next_obs_b_off, next_obs_b_on], dim=0)
                    actions_b = torch.cat([actions_b_off, actions_b_on], dim=0)
                    rewards_b = torch.cat([rewards_b_off, rewards_b_on], dim=0)
                    terminated_b = torch.cat([terminated_b_off, terminated_b_on], dim=0)

                    # Update critic
                    alpha = self.log_alpha.exp().item()
                    loss_critic = self.agent.model.loss_critic(
                        {"state": obs_b},
                        {"state": next_obs_b},
                        actions_b,
                        rewards_b,
                        terminated_b,
                        self.gamma,
                        alpha,
                    )
                    self.critic_optimizer.zero_grad()
                    loss_critic.backward()
                    self.critic_optimizer.step()

                    # Update target critic every critic update
                    self.agent.model.update_target_critic(self.target_ema_rate)

                # Update actor once with the final batch
                loss_actor = self.agent.model.loss_actor(
                    {"state": obs_b},
                    alpha,
                )
                
                # Log actor entropy
                with torch.no_grad():
                    dist = self.agent.model.get_policy_dist({"state": obs_b})
                    entropy = dist.entropy().mean()
                    wandb.log({"actor_entropy": entropy.item()}, step=self.itr)

                # Log critic Q-values
                with torch.no_grad():
                    q_values = self.agent.model.get_q_value({"state": obs_b}, actions_b)
                    wandb.log({"avg_q_value": q_values.mean().item()}, step=self.itr)
                # Add KL penalty if enabled
                if self.use_kl_loss:
                    dist_current = self.agent.model.get_policy_dist({"state": obs_b})
                    dist_ref = self.actor_pretrained.get_policy_dist({"state": obs_b})

                    kl_loss = kl_divergence(dist_current, dist_ref).mean()

                    loss_actor += self.kl_coef * kl_loss

                    if self.use_wandb:
                        wandb.log({"kl_loss": kl_loss.item()}, step=self.itr)
                self.actor_optimizer.zero_grad()
                loss_actor.backward()
                if self.max_grad_norm is not None:
                    torch.nn.utils.clip_grad_norm_(
                        self.agent.model.network.parameters(), self.max_grad_norm
                    )
                self.actor_optimizer.step()

                # Update temperature parameter
                self.log_alpha_optimizer.zero_grad()
                loss_alpha = self.agent.model.loss_temperature(
                    {"state": obs_b},
                    self.log_alpha.exp(),  # with grad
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

            # Log loss and save metrics
            run_results.append(
                {
                    "itr": self.itr,
                    "step": cnt_train_step,
                }
            )
            if self.itr % self.log_freq == 0 and self.itr > self.n_explore_steps:
                time = timer()
                if eval_mode:
                    log.info(
                        f"eval: success rate {success_rate:8.4f} | avg episode reward {avg_episode_reward:8.4f} | avg best reward {avg_best_reward:8.4f}"
                    )
                    if self.use_wandb:
                        wandb.log(
                            {
                                "success rate - eval": success_rate,
                                "avg episode reward - eval": avg_episode_reward,
                                "avg best reward - eval": avg_best_reward,
                                "num episode - eval": num_episode_finished,
                            },
                            step=self.itr,
                            commit=False,
                        )
                    run_results[-1]["eval_success_rate"] = success_rate
                    run_results[-1]["eval_episode_reward"] = avg_episode_reward
                    run_results[-1]["eval_best_reward"] = avg_best_reward
                else:
                    log.info(
                        f"{self.itr}: step {cnt_train_step:8d} | loss actor {loss_actor:8.4f} | loss critic {loss_critic:8.4f} | reward {avg_episode_reward:8.4f} | alpha {alpha:8.4f} | t:{time:8.4f}"
                    )
                    # Log takeover count
                    num_takeovers = np.sum(takeovers).item() if not eval_mode else 0

                    if self.use_wandb:
                        wandb.log(
                            {
                                "total env step": cnt_train_step,
                                "loss - actor": loss_actor,
                                "loss - critic": loss_critic,
                                "entropy coeff": alpha,
                                "avg episode reward - train": avg_episode_reward,
                                "num episode - train": num_episode_finished,
                                "takeovers - train": num_takeovers,
                            },
                            step=self.itr,
                            commit=True,
                        )
                    run_results[-1]["train_episode_reward"] = avg_episode_reward
                with open(self.result_path, "wb") as f:
                    pickle.dump(run_results, f)
            self.itr += 1