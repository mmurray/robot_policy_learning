import os
import pickle
import einops
import numpy as np
import torch
import logging
import wandb
from collections import deque

from rpl.trainers.base_trainer import BaseTrainer
from rpl.utils.scheduler_utils import CosineAnnealingWarmupRestarts
from rpl.utils.runtime_utils import Timer

log = logging.getLogger(__name__)


class IDQLTrainer(BaseTrainer):
    """
    Implicit Diffusion Q-Learning (IDQL) Trainer
    """

    def __init__(self, gamma, buffer_size, critic_tau,
                 actor_lr, actor_weight_decay, actor_lr_scheduler,
                 critic_lr, critic_weight_decay, critic_lr_scheduler,
                 num_train_iters, num_critic_warmup_iters, batch_size,
                 num_steps, act_steps,
                 sparse_reward=False,
                 max_grad_norm=None,
                 scale_reward_factor=1.0,
                 use_expectile_exploration=False,
                 replay_ratio=1,
                 eval_deterministic=False,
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

        # Optimizers
        self.actor_optimizer = torch.optim.AdamW(
            self.model.actor.parameters(),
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
            self.model.critic_q.parameters(),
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
            self.model.critic_v.parameters(),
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

        # Replay buffers
        self.obs_buffer = deque(maxlen=buffer_size)
        self.next_obs_buffer = deque(maxlen=buffer_size)
        self.action_buffer = deque(maxlen=buffer_size)
        self.reward_buffer = deque(maxlen=buffer_size)
        self.terminated_buffer = deque(maxlen=buffer_size)

    def train(self):
        self.model.cuda()
        timer = Timer()
        run_results = []
        cnt_train_step = 0
        last_iter_eval = False
        done_venv = np.zeros((1, self.num_envs))

        while self.itr < self.num_train_iters:
            eval_mode = self.itr % self.val_freq == 0
            self.model.eval() if eval_mode else self.model.train()

            firsts_trajs = np.zeros((self.num_steps + 1, self.num_envs))
            prev_obs_venv = self.reset_env_all() if self.reset_at_iteration or eval_mode else None
            
            if prev_obs_venv is not None:
                firsts_trajs[0] = 1
                cond = {}
                if "desired_goal" in prev_obs_venv.keys():
                    cond["desired_goal"] = prev_obs_venv["desired_goal"]
                    cond["achieved_goal"] = prev_obs_venv["achieved_goal"]
                    cond["observation"] = prev_obs_venv["observation"]
                    cond["state"] = np.concatenate([cond["observation"], cond["desired_goal"]], axis=-1)
                    cond["state"] = torch.from_numpy(cond["state"]).float().cuda()
                else:
                    cond["state"] = torch.from_numpy(prev_obs_venv["state"]).float().cuda()
                prev_obs_venv = cond
            else:
                firsts_trajs[0] = done_venv
                prev_obs_venv = self.prev_obs_venv

            reward_trajs = np.zeros((self.num_steps, self.num_envs))

            for step in range(self.num_steps):
                with torch.no_grad():
                    cond = {"state": prev_obs_venv["state"].float().to(self.device)}
                    samples = self.model(
                        cond=cond,
                        deterministic=eval_mode and self.eval_deterministic,
                        use_expectile_exploration=self.use_expectile_exploration,
                    ).cpu().numpy()
                actions = samples[:, :self.act_steps]
                obs, rewards, terminated, truncated, info = self.venv.step(actions)
                done_venv = terminated | truncated
                reward_trajs[step] = rewards
                firsts_trajs[step + 1] = done_venv

                cond = {}
                if "desired_goal" in obs.keys():
                    cond["desired_goal"] = obs["desired_goal"]
                    cond["achieved_goal"] = obs["achieved_goal"]
                    cond["observation"] = obs["observation"]
                    cond["state"] = np.concatenate([cond["observation"], cond["desired_goal"]], axis=-1)
                    cond["state"] = torch.from_numpy(cond["state"]).float().cuda()
                else:
                    cond["state"] = torch.from_numpy(obs["state"]).float().cuda()

                if not eval_mode:
                    next_state = cond["state"]
                    for i in range(self.num_envs):
                        if truncated[i]:
                            next_state[i] = torch.from_numpy(info[i]["final_obs"]["state"]).float().cuda()
                    self.obs_buffer.append(prev_obs_venv["state"].cpu().numpy())
                    self.next_obs_buffer.append(next_state.cpu().numpy())
                    self.action_buffer.append(actions)
                    self.reward_buffer.append(rewards * self.scale_reward_factor)
                    self.terminated_buffer.append(terminated)

                prev_obs_venv["state"] = cond["state"].float().to(self.device)
                self.prev_obs_venv = prev_obs_venv
                cnt_train_step += self.num_envs * self.act_steps if not eval_mode else 0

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

            # Training
            if not eval_mode:
                obs = einops.rearrange(np.array(self.obs_buffer), "s e h d -> (s e) h d")
                next_obs = einops.rearrange(np.array(self.next_obs_buffer), "s e h d -> (s e) h d")
                actions = einops.rearrange(np.array(self.action_buffer), "s e h d -> (s e) h d")
                rewards = np.array(self.reward_buffer).reshape(-1)
                dones = np.array(self.terminated_buffer).reshape(-1)

                num_batches = int(len(obs) * self.replay_ratio / self.batch_size)
                for _ in range(num_batches):
                    idxs = np.random.choice(len(obs), self.batch_size)
                    obs_b = torch.from_numpy(obs[idxs]).float().to(self.device)
                    next_obs_b = torch.from_numpy(next_obs[idxs]).float().to(self.device)
                    actions_b = torch.from_numpy(actions[idxs]).float().to(self.device)
                    reward_b = torch.from_numpy(rewards[idxs]).float().to(self.device)
                    done_b = torch.from_numpy(dones[idxs]).float().to(self.device)

                    loss_v = self.model.loss_critic_v({"state": obs_b}, actions_b)
                    self.critic_v_optimizer.zero_grad()
                    loss_v.backward()
                    self.critic_v_optimizer.step()

                    loss_q = self.model.loss_critic_q(
                        {"state": obs_b}, {"state": next_obs_b},
                        actions_b, reward_b, done_b, self.gamma,
                    )
                    self.critic_q_optimizer.zero_grad()
                    loss_q.backward()
                    self.critic_q_optimizer.step()

                    self.model.update_target_critic(self.critic_tau)
                    loss_actor = self.model.loss(actions_b, {"state": obs_b})
                    self.actor_optimizer.zero_grad()
                    loss_actor.backward()
                    if self.itr >= self.num_critic_warmup_iters:
                        if self.max_grad_norm is not None:
                            torch.nn.utils.clip_grad_norm_(self.model.actor.parameters(), self.max_grad_norm)
                        self.actor_optimizer.step()

            self.actor_lr_scheduler.step()
            self.critic_q_lr_scheduler.step()
            self.critic_v_lr_scheduler.step()

            if self.itr % self.save_model_freq == 0 or self.itr == self.num_train_iters - 1:
                self.save_checkpoint(self.model, self.itr)

            if self.itr % self.log_freq == 0:
                time = timer()
                if eval_mode:
                    log.info(
                        f"eval: success rate {success_rate:8.4f} | avg episode reward {avg_episode_reward:8.4f} | avg best reward {avg_best_reward:8.4f}"
                    )
                    if self.use_wandb:
                        wandb.log({
                            "success rate - eval": success_rate,
                            "avg episode reward - eval": avg_episode_reward,
                            "avg best reward - eval": avg_best_reward,
                            "num episode - eval": num_episode_finished,
                        }, step=self.itr, commit=False)
                else:
                    log.info(
                        f"{self.itr}: step {cnt_train_step:8d} | loss actor {loss_actor:.4f} | reward {avg_episode_reward:.4f} | t:{time:.2f}"
                    )
                    if self.use_wandb:
                        wandb.log({
                            "total env step": cnt_train_step,
                            "loss - actor": loss_actor,
                            "loss - critic v": loss_v,
                            "loss - critic q": loss_q,
                            "avg episode reward - train": avg_episode_reward,
                            "num episode - train": num_episode_finished,
                        }, step=self.itr)

            self.itr += 1