"""
PPO trainer for Gaussian policy.
"""

import os
import math
import pickle
import logging
import numpy as np
import torch
import einops
import wandb
from rpl.trainers.base_trainer import BaseTrainer
from rpl.utils.scheduler_utils import CosineAnnealingWarmupRestarts
from rpl.utils.runtime_utils import Timer
from rpl.utils.reward_utils import RunningRewardScaler, densify_rewards

log = logging.getLogger(__name__)

class GaussianPPOTrainer(BaseTrainer):
    """
    PPO trainer for Gaussian policy.
    """

    def __init__(
        self,
        gamma,
        num_train_iters,
        num_critic_warmup_iters,
        num_steps,
        num_cond_steps,
        actor_lr,
        actor_weight_decay,
        actor_lr_scheduler,
        critic_lr,
        critic_weight_decay,
        critic_lr_scheduler,
        gae_lambda,
        target_kl,
        update_epochs,
        act_steps,
        obs_dim,
        action_dim,
        batch_size,
        entropy_coef=0,
        vf_coef=0,
        save_full_observations=False,
        logprob_batch_size=10000,
        reward_scale_running=False,
        reward_scale_const=1,
        use_bc_loss=False,
        bc_loss_coeff=0,
        max_grad_norm=None,
        sparse_reward=False,
        agent=None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.gamma = gamma
        self.num_train_iters = num_train_iters
        self.num_critic_warmup_iters = num_critic_warmup_iters
        self.num_steps = num_steps
        self.num_cond_steps = num_cond_steps
        self.act_steps = act_steps
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.batch_size = batch_size
        self.update_epochs = update_epochs
        self.target_kl = target_kl
        self.entropy_coef = entropy_coef
        self.vf_coef = vf_coef
        self.save_full_observations = save_full_observations
        self.reward_scale_running = reward_scale_running
        self.reward_scale_const = reward_scale_const
        self.use_bc_loss = use_bc_loss
        self.bc_loss_coeff = bc_loss_coeff
        self.max_grad_norm = max_grad_norm
        self.logprob_batch_size = logprob_batch_size
        self.gae_lambda = gae_lambda
        self.sparse_reward = sparse_reward
        self.agent = agent
        self.itr = 0

        if agent is not None:
            print(f"Using agent model")
            self.model = agent.model

        self.actor_optimizer = torch.optim.AdamW(
            self.model.actor_ft.parameters(),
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
            self.model.critic.parameters(),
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

        if reward_scale_running:
            self.running_reward_scaler = RunningRewardScaler(self.num_envs)

    def train(self):
        self.model.cuda()
        timer = Timer()
        run_results = []
        cnt_train_step = 0
        done_venv = np.zeros((1, self.num_envs))

        while self.itr < self.num_train_iters:
            eval_mode = self.itr % self.val_freq == 0
            self.model.eval() if eval_mode else self.model.train()
            last_itr_eval = eval_mode

            options_venv = [{} for _ in range(self.num_envs)] 

            firsts_trajs = np.zeros((self.num_steps + 1, self.num_envs))
            if self.reset_at_iteration or eval_mode or last_itr_eval:
                prev_obs_venv = self.reset_env_all(options_venv=options_venv)
                cond = {}
                if "desired_goal" in prev_obs_venv.keys():
                    cond["desired_goal"] = prev_obs_venv["desired_goal"]
                    cond["achieved_goal"] = prev_obs_venv["achieved_goal"]
                    cond["observation"] = prev_obs_venv["observation"]
                    cond["state"] = np.concatenate([cond["observation"], cond["desired_goal"]], axis=-1)
                    cond["state"] = torch.from_numpy(cond["state"]).float().cuda()
                else:
                    cond["state"] = torch.from_numpy(prev_obs_venv["state"]).float().cuda()
                # update for next step
                prev_obs_venv = cond
                firsts_trajs[0] = 1
                if self.agent is not None:
                    self.agent.reset(prev_obs_venv)
            else:
                firsts_trajs[0] = done_venv

            obs_trajs = {
                "state": np.zeros(
                    (self.num_steps, self.num_envs, self.num_cond_steps, self.obs_dim)
                )
            }
            samples_trajs = np.zeros(
                (
                    self.num_steps,
                    self.num_envs,
                    self.act_steps,
                    self.action_dim,
                )
            )
            reward_trajs = np.zeros((self.num_steps, self.num_envs))
            terminated_trajs = np.zeros((self.num_steps, self.num_envs))
            intervention_trajs = np.zeros((self.num_steps, self.num_envs))
            if self.save_full_observations:
                obs_full_trajs = np.empty((0, self.num_envs, self.obs_dim))
                obs_full_trajs = np.vstack(
                    (obs_full_trajs, prev_obs_venv["state"][:, -1][None])
                )

            for step in range(self.num_steps):
                if step % 10 == 0:
                    print(f"Processed step {step} of {self.num_steps}")

                agent_reward_venv = np.zeros((self.num_envs,))
                interventions_venv = np.zeros((self.num_envs,))

                with torch.no_grad():
                    cond = {
                        "state": prev_obs_venv["state"]
                        .float()
                        .to(self.device)
                    }
                    if self.agent is None:
                        samples = self.model(
                            cond=cond,
                            deterministic=eval_mode,
                        )
                        output_venv = samples.cpu().numpy()
                    else:
                        output = self.agent.act(prev_obs_venv, eval_mode=eval_mode)
                        output_venv = output['actions']
                        if 'rewards' in output:
                            agent_reward_venv = output['rewards']
                        if 'interventions' in output:
                            interventions_venv = output['interventions']
                        
                action_venv = output_venv[:, : self.act_steps]

                obs_venv, reward_venv, terminated_venv, truncated_venv, info_venv = (
                    self.venv.step(action_venv)
                )

                reward_venv = reward_venv + agent_reward_venv
                done_venv = terminated_venv | truncated_venv

                if self.save_full_observations:
                    obs_full_venv = np.array(
                        [info["full_obs"]["state"] for info in info_venv]
                    )
                    obs_full_trajs = np.vstack(
                        (obs_full_trajs, obs_full_venv.transpose(1, 0, 2))
                    )

                obs_trajs["state"][step] = prev_obs_venv["state"].cpu()
                samples_trajs[step] = output_venv
                reward_trajs[step] = reward_venv
                terminated_trajs[step] = terminated_venv
                intervention_trajs[step] = interventions_venv
                firsts_trajs[step + 1] = done_venv

                cond = {}
                if "desired_goal" in obs_venv.keys():
                    cond["desired_goal"] = obs_venv["desired_goal"]
                    cond["achieved_goal"] = obs_venv["achieved_goal"]
                    cond["observation"] = obs_venv["observation"]
                    cond["state"] = np.concatenate([cond["observation"], cond["desired_goal"]], axis=-1)
                    cond["state"] = torch.from_numpy(cond["state"]).float().cuda()
                else:
                    cond["state"] = torch.from_numpy(obs_venv["state"]).float().cuda()
                # update for next step
                obs_venv = cond
                prev_obs_venv = obs_venv

                cnt_train_step += self.num_envs * self.act_steps if not eval_mode else 0

            # Summarize episode reward --- this needs to be handled differently depending on whether the environment is reset after each iteration. Only count episodes that finish within the iteration.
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
                intervention_trajs_split = [
                    intervention_trajs[start : end + 1, env_ind]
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

                # densified_trajs = densify_rewards(reward_trajs_split, 5)
                # for (env_ind, start, end), dense_rewards in zip(episodes_start_end, densified_trajs):
                #     reward_trajs[start : end + 1, env_ind] = dense_rewards
            else:
                episode_reward = np.array([])
                num_episode_finished = 0
                avg_episode_reward = 0
                avg_best_reward = 0
                success_rate = 0
                log.info("[WARNING] No episode completed within the iteration!")

            # Update models
            if not eval_mode:
                with torch.no_grad():
                    obs_trajs["state"] = (
                        torch.from_numpy(obs_trajs["state"]).float().to(self.device)
                    )

                    num_split = math.ceil(
                        self.num_envs * self.num_steps / self.logprob_batch_size
                    )
                    obs_ts = [{} for _ in range(num_split)]
                    obs_k = einops.rearrange(
                        obs_trajs["state"],
                        "s e ... -> (s e) ...",
                    )
                    obs_ts_k = torch.split(obs_k, self.logprob_batch_size, dim=0)
                    for i, obs_t in enumerate(obs_ts_k):
                        obs_ts[i]["state"] = obs_t

                    values_trajs = np.empty((0, self.num_envs))
                    for obs in obs_ts:
                        values = self.model.critic(obs).cpu().numpy().flatten()
                        values_trajs = np.vstack(
                            (values_trajs, values.reshape(-1, self.num_envs))
                        )

                    samples_t = einops.rearrange(
                        torch.from_numpy(samples_trajs).float().to(self.device),
                        "s e h d -> (s e) h d",
                    )
                    samples_ts = torch.split(samples_t, self.logprob_batch_size, dim=0)
                    logprobs_trajs = np.empty((0))
                    for obs_t, samples_t in zip(obs_ts, samples_ts):
                        logprobs = (
                            self.model.get_logprobs(obs_t, samples_t)[0].cpu().numpy()
                        )
                        logprobs_trajs = np.concatenate(
                            (
                                logprobs_trajs,
                                logprobs.reshape(-1),
                            )
                        )

                    if self.reward_scale_running:
                        reward_trajs_transpose = self.running_reward_scaler(
                            reward=reward_trajs.T, first=firsts_trajs[:-1].T
                        )
                        reward_trajs = reward_trajs_transpose.T

                    obs_venv_ts = {
                        "state": obs_venv["state"]
                        .float()
                        .to(self.device)
                    }
                    advantages_trajs = np.zeros_like(reward_trajs)
                    lastgaelam = 0
                    for t in reversed(range(self.num_steps)):
                        if t == self.num_steps - 1:
                            nextvalues = (
                                self.model.critic(obs_venv_ts)
                                .reshape(1, -1)
                                .cpu()
                                .numpy()
                            )
                        else:
                            nextvalues = values_trajs[t + 1]
                        nonterminal = 1.0 - terminated_trajs[t]
                        delta = (
                            reward_trajs[t] * self.reward_scale_const
                            + self.gamma * nextvalues * nonterminal
                            - values_trajs[t]
                        )
                        advantages_trajs[t] = lastgaelam = (
                            delta
                            + self.gamma * self.gae_lambda * nonterminal * lastgaelam
                        )
                    returns_trajs = advantages_trajs + values_trajs

                obs_k = {
                    "state": einops.rearrange(
                        obs_trajs["state"],
                        "s e ... -> (s e) ...",
                    )
                }
                samples_k = einops.rearrange(
                    torch.tensor(samples_trajs, device=self.device).float(),
                    "s e h d -> (s e) h d",
                )
                returns_k = (
                    torch.tensor(returns_trajs, device=self.device).float().reshape(-1)
                )
                values_k = (
                    torch.tensor(values_trajs, device=self.device).float().reshape(-1)
                )
                advantages_k = (
                    torch.tensor(advantages_trajs, device=self.device)
                    .float()
                    .reshape(-1)
                )
                logprobs_k = torch.tensor(logprobs_trajs, device=self.device).float()

                total_steps = self.num_steps * self.num_envs
                clipfracs = []
                for update_epoch in range(self.update_epochs):
                    flag_break = False
                    inds_k = torch.randperm(total_steps, device=self.device)
                    num_batch = max(1, total_steps // self.batch_size)
                    for batch in range(num_batch):
                        start = batch * self.batch_size
                        end = start + self.batch_size
                        inds_b = inds_k[start:end]
                        obs_b = {"state": obs_k["state"][inds_b]}
                        samples_b = samples_k[inds_b]
                        returns_b = returns_k[inds_b]
                        values_b = values_k[inds_b]
                        advantages_b = advantages_k[inds_b]
                        logprobs_b = logprobs_k[inds_b]

                        (
                            pg_loss,
                            entropy_loss,
                            v_loss,
                            clipfrac,
                            approx_kl,
                            ratio,
                            bc_loss,
                            std,
                        ) = self.model.loss(
                            obs_b,
                            samples_b,
                            returns_b,
                            values_b,
                            advantages_b,
                            logprobs_b,
                            use_bc_loss=self.use_bc_loss,
                        )
                        loss = (
                            pg_loss
                            + entropy_loss * self.entropy_coef
                            + v_loss * self.vf_coef
                            + bc_loss * self.bc_loss_coeff
                        )
                        clipfracs += [clipfrac]

                        self.actor_optimizer.zero_grad()
                        self.critic_optimizer.zero_grad()
                        loss.backward()
                        if self.itr >= self.num_critic_warmup_iters:
                            if self.max_grad_norm is not None:
                                torch.nn.utils.clip_grad_norm_(
                                    self.model.actor_ft.parameters(), self.max_grad_norm
                                )
                            self.actor_optimizer.step()
                        self.critic_optimizer.step()
                        log.info(
                            f"approx_kl: {approx_kl}, update_epoch: {update_epoch}, num_batch: {num_batch}"
                        )

                        if self.target_kl is not None and approx_kl > self.target_kl:
                            flag_break = True
                            break
                    if flag_break:
                        break

                # Explained variation of future rewards using value function
                y_pred, y_true = values_k.cpu().numpy(), returns_k.cpu().numpy()
                var_y = np.var(y_true)
                explained_var = (
                    np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y
                )

            if self.itr >= self.num_critic_warmup_iters:
                self.actor_lr_scheduler.step()
            self.critic_lr_scheduler.step()

            # self.model.step()

            # Save model
            if self.itr % self.save_model_freq == 0 or self.itr == self.num_train_iters - 1:
                self.save_checkpoint(self.model, self.itr)
            
            # Log loss and save metrics
            run_results.append(
                {
                    "itr": self.itr,
                    "step": cnt_train_step,
                }
            )
            if self.save_trajs:
                run_results[-1]["obs_full_trajs"] = obs_full_trajs
                run_results[-1]["obs_trajs"] = obs_trajs
                run_results[-1]["action_trajs"] = samples_trajs
                run_results[-1]["reward_trajs"] = reward_trajs
            
            if self.itr % self.log_freq == 0:
                time = timer()
                run_results[-1]["time"] = time
                if eval_mode:
                    log.info(
                        f"eval: success rate {success_rate:8.4f} | avg episode reward {avg_episode_reward:8.4f} | avg best reward {avg_best_reward:8.4f}"
                    )
                    print(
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
                    else:
                        print({
                                "success rate - eval": success_rate,
                                "avg episode reward - eval": avg_episode_reward,
                                "avg best reward - eval": avg_best_reward,
                                "num episode - eval": num_episode_finished,
                            })
                    run_results[-1]["eval_success_rate"] = success_rate
                    run_results[-1]["eval_episode_reward"] = avg_episode_reward
                    run_results[-1]["eval_best_reward"] = avg_best_reward
                else:
                    log.info(
                        f"{self.itr}: step {cnt_train_step:8d} | loss {loss:8.4f} | pg loss {pg_loss:8.4f} | value loss {v_loss:8.4f} | ent {-entropy_loss:8.4f} | reward {avg_episode_reward:8.4f} | t:{time:8.4f}"
                    )
                    if self.use_wandb:
                        wandb.log(
                            {
                                "total env step": cnt_train_step,
                                "loss": loss,
                                "pg loss": pg_loss,
                                "value loss": v_loss,
                                "entropy": -entropy_loss,
                                "std": std,
                                "approx kl": approx_kl,
                                "ratio": ratio,
                                "clipfrac": np.mean(clipfracs),
                                "explained variance": explained_var,
                                "avg episode reward - train": avg_episode_reward,
                                "num episode - train": num_episode_finished,
                            },
                            step=self.itr,
                            commit=True,
                        )
                    run_results[-1]["train_episode_reward"] = avg_episode_reward
                with open(self.result_path, "wb") as f:
                    pickle.dump(run_results, f)

            # Save checkpoint, log metrics etc. can be added here as needed.

            self.itr += 1
