import os
import pickle
import logging
import numpy as np
import torch
import wandb
import copy
import h5py
import datetime
from collections import deque
from torch.distributions import Normal, Independent, kl_divergence
from torch.utils.tensorboard import SummaryWriter
from rpl.trainers.base_trainer import BaseTrainer
from rpl.utils.scheduler_utils import CosineAnnealingWarmupRestarts
from rpl.utils.runtime_utils import Timer
from rpl.utils.reward_utils import RunningRewardScaler, densify_rewards

log = logging.getLogger(__name__)


#TODO: move to utils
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
        alpha_lr,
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
        reward_scale_running=False,
        scale_reward_factor=1,
        max_grad_norm=None,
        sparse_reward=False,
        use_kl_loss=False,
        kl_coef=0.1,
        kl_coef_anneal_iters=500,
        agent=None,
        save_dataset=False,
        dataset_name="rl_trajectories",
        trajectory_buffer_size=10000000,  # How many trajectories to buffer before saving
        save_dataset_freq=10,         # How often to save trajectories (in iterations)
        reward_processor=None,
        takeover_terminal_state=False,
        use_tensorboard=True,
        tensorboard_log_dir=None,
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
        self.scale_reward_factor = scale_reward_factor
        self.max_grad_norm = max_grad_norm
        self.sparse_reward = sparse_reward
        self.force_train = False
        self.itr = 0
        
        # Takeover terminal state configuration
        self.takeover_terminal_state = takeover_terminal_state

        # Tensorboard (TODO: move to base trainer)
        self.use_tensorboard = use_tensorboard
        self.tensorboard_writer = None
        if self.use_tensorboard:
            if tensorboard_log_dir is None:
                tensorboard_log_dir = os.path.join("runs", f"rlpd_experiment_{self.itr}")
            self.tensorboard_writer = SummaryWriter(log_dir=tensorboard_log_dir)
            log.info(f"TensorBoard logging enabled. Log directory: {tensorboard_log_dir}")
            if self.takeover_terminal_state:
                log.info("Takeover terminal state mode enabled - takeovers will be treated as episode terminations")
        
        # RLPD specific parameters
        self.target_ema_rate = target_ema_rate
        self.critic_num_update = critic_num_update
        self.buffer_size = buffer_size
        self.n_eval_episode = n_eval_episode
        self.n_explore_steps = n_explore_steps
        self.offline_dataset = offline_dataset

        # Dataset saving parameters
        self.save_dataset = save_dataset
        self.dataset_name = dataset_name
        self.dataset_file_path = None
        self.total_episodes_saved = 0
        
        # New buffering parameters
        self.trajectory_buffer_size = trajectory_buffer_size
        self.save_dataset_freq = save_dataset_freq
        self.trajectory_buffer = []  # Buffer to store trajectories
        self.last_save_itr = 0       # Track last iteration when trajectories were saved

        # self.densify_rewards = densify_rewards
        # self.pre_intervention_steps = pre_intervention_steps
        self.reward_processor = reward_processor
        
        # Initialize dataset file if saving is enabled
        if self.save_dataset:
            self.dataset_file_path = os.path.join(self.output_dir, f"{self.dataset_name}.hdf5")
            
            # Initialize the HDF5 file
            with h5py.File(self.dataset_file_path, 'w') as f:
                version = getattr(self.agent.model, 'version', 'unknown')
                f.attrs['policy_version'] = str(version)
                f.attrs['training_start_time'] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                f.attrs['takeover_terminal_state'] = str(self.takeover_terminal_state)  # NEW: Track this setting
            
            log.info(f"Will save training trajectories to: {self.dataset_file_path} (buffered, save frequency: {save_dataset_freq} iterations)")
            if self.takeover_terminal_state:
                log.info("Takeover terminal state mode enabled - takeovers will be treated as episode terminations")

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
            lr=alpha_lr,
        )

        if reward_scale_running:
            self.running_reward_scaler = RunningRewardScaler(self.num_envs)

        self.use_kl_loss = use_kl_loss
        self.kl_coef = kl_coef
        self.kl_coef_anneal_iters = kl_coef_anneal_iters

        if self.use_kl_loss:
            # Clone frozen pretrained actor
            self.actor_pretrained = copy.deepcopy(self.agent.model.network)
            for param in self.actor_pretrained.parameters():
                param.requires_grad = False
            self.actor_pretrained.eval()
            self.actor_pretrained.to(self.device)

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

    def buffer_trajectory(self, trajectory_data, episode_id=None):
        """
        Add a trajectory to the buffer instead of immediately saving it.
        Only buffer meaningful trajectories that represent complete episodes.
        
        Args:
            trajectory_data: Dictionary containing trajectory data
            episode_id: Optional ID for the trajectory
        """
        if not self.save_dataset:
            return

        # Filter out empty or very short trajectories (less than 2 steps)
        if len(trajectory_data.get('states', [])) < 2:
            return
            
        # Make a copy to avoid reference issues
        trajectory_copy = {k: v.copy() if isinstance(v, list) else v for k, v in trajectory_data.items()}
        
        # Add metadata
        trajectory_metadata = {
            'iteration': self.itr,
            'timestamp': datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'episode_id': episode_id if episode_id is not None else self.total_episodes_saved + len(self.trajectory_buffer),
            'episode_length': len(trajectory_data.get('states', [])),
        }
        
        # Add to buffer
        self.trajectory_buffer.append((trajectory_copy, trajectory_metadata))
        
        # Check if we should save based on buffer size
        if len(self.trajectory_buffer) >= self.trajectory_buffer_size:
            self.save_buffered_trajectories()
            
    def should_save_trajectories(self):
        """Check if trajectories should be saved based on iteration frequency"""
        return self.save_dataset and (self.itr - self.last_save_itr >= self.save_dataset_freq)
    
    def save_buffered_trajectories(self):
        """Save all buffered trajectories to the HDF5 file"""
        if not self.save_dataset or not self.trajectory_buffer:
            return
            
        try:
            # Only open the file once to save all trajectories
            with h5py.File(self.dataset_file_path, 'a') as f:
                for trajectory_data, metadata in self.trajectory_buffer:
                    # Create a group for this episode
                    episode_id = metadata['episode_id']
                    grp = f.create_group(f'episode_{episode_id}')
                    
                    # Save each component of the trajectory
                    for key, data in trajectory_data.items():
                        if len(data) > 0:  # Only save non-empty data
                            if key == 'states' or key == 'actions':
                                # Stack arrays for states and actions
                                try:
                                    stacked_data = np.vstack(data).astype(np.float32)
                                    grp.create_dataset(key, data=stacked_data)
                                except Exception as e:
                                    log.warning(f"Error saving {key} data: {e}")
                                    # Fallback to saving as individual datasets
                                    for i, item in enumerate(data):
                                        grp.create_dataset(f"{key}_{i}", data=np.array(item, dtype=np.float32))
                            else:
                                # Convert list to array for other data
                                try:
                                    if key == 'dones':
                                        dtype = np.bool_
                                    else:
                                        dtype = np.float32
                                    grp.create_dataset(key, data=np.array(data, dtype=dtype))
                                except Exception as e:
                                    log.warning(f"Error saving {key} data: {e}")
                                    # Try a more robust conversion
                                    if key == 'dones':
                                        converted_data = [bool(x) for x in data]
                                        grp.create_dataset(key, data=np.array(converted_data, dtype=np.bool_))
                                    else:
                                        converted_data = [float(x) for x in data]
                                        grp.create_dataset(key, data=np.array(converted_data, dtype=np.float32))
                                    
                    # Add metadata as attributes
                    for meta_key, meta_value in metadata.items():
                        grp.attrs[meta_key] = str(meta_value)
                    
            # Successfully saved - update counters
            self.total_episodes_saved += len(self.trajectory_buffer)
            self.last_save_itr = self.itr
            
            log.info(f"Saved {len(self.trajectory_buffer)} buffered trajectories to dataset")
            
            # Clear the buffer
            self.trajectory_buffer = []
            
        except Exception as e:
            log.error(f"Failed to save buffered trajectories to dataset: {e}")

    def pretrain_critic(self, num_steps=50):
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
            
            # Debug: Check what keys are available in the dataset
            if step == 0:
                print(f"Available keys in states_and_next: {states_and_next.keys()}")
                print(f"State shape: {states_and_next['state'].shape}")
            #     if 'desired_goal' in states_and_next:
            #         print(f"Desired goal shape: {states_and_next['desired_goal'].shape}")
            
            obs_b_state = states_and_next["state"].float().to(self.device)
            next_obs_b_state = states_and_next["next_state"].float().to(self.device)

            obs_b_tensor = obs_b_state.view(obs_b_state.shape[0], -1)  # [256, cond_steps*6]
            next_obs_b_tensor = next_obs_b_state.view(next_obs_b_state.shape[0], -1)  # [256, cond_steps*6]

            # Wrap back in dictionaries as the model expects
            obs_b = {"state": obs_b_tensor}
            next_obs_b = {"state": next_obs_b_tensor}

            actions_b = actions.float().to(self.device)
            rewards_b = rewards.float().to(self.device).view(-1) * self.scale_reward_factor
            terminated_b = terminated.float().to(self.device).view(-1)

            alpha = self.log_alpha.exp().item()

            loss_critic = self.agent.model.loss_critic(
                obs_b,
                next_obs_b,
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


        # # DEBUG (TODO: could remove this)
        # with torch.no_grad():
        #     try:
        #         # Test the critic on a sample batch
        #         sample_batch = next(iter(dataloader))
        #         actions, states_and_next, rewards, terminated = sample_batch
        #         obs_test = {"state": states_and_next["state"][:32].float().to(self.device)}
        #         actions_test = actions[:32].float().to(self.device)
                
        #         q_vals = self.agent.model.get_q_value(obs_test, actions_test)
        #         print(f"✅ Post-pretraining Q-values: mean={q_vals.mean():.3f}, std={q_vals.std():.3f}")
        #         print(f"✅ Reward distribution in test batch: mean={rewards[:32].float().mean():.3f}")
                
        #         if self.use_wandb:
        #             wandb.log({
        #                 "pretrain_final_q_mean": q_vals.mean().item(),
        #                 "pretrain_final_q_std": q_vals.std().item(),
        #             }, step=0)
        #     except Exception as e:
        #         print(f"⚠️ Pretraining diagnostic failed: {e}")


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
        batch_size = 100000  # or whatever fits in your memory

        dataloader_offline = torch.utils.data.DataLoader(
            self.offline_dataset,
            batch_size=batch_size,
            drop_last=False,
            shuffle=False  # Important for consistent loading
        )

        # Collect data in chunks
        obs_buffer_off_list = []
        next_obs_buffer_off_list = []
        action_buffer_off_list = []
        reward_buffer_off_list = []
        terminated_buffer_off_list = []

        for batch in dataloader_offline:
            actions, states_and_next, rewards, terminated = batch
            states = states_and_next["state"]
            next_states = states_and_next["next_state"]
            
            obs_buffer_off_list.append(states.cpu().numpy())
            next_obs_buffer_off_list.append(next_states.cpu().numpy())
            action_buffer_off_list.append(actions.cpu().numpy())
            reward_buffer_off_list.append(rewards.cpu().numpy().flatten() * self.scale_reward_factor)
            terminated_buffer_off_list.append(terminated.cpu().numpy().flatten())

        # Concatenate all chunks
        obs_buffer_off = np.concatenate(obs_buffer_off_list, axis=0)
        next_obs_buffer_off = np.concatenate(next_obs_buffer_off_list, axis=0)
        action_buffer_off = np.concatenate(action_buffer_off_list, axis=0)
        reward_buffer_off = np.concatenate(reward_buffer_off_list, axis=0)
        terminated_buffer_off = np.concatenate(terminated_buffer_off_list, axis=0)
        
        # convert offline buffers to deques
        # we do this because we will append interventions to them
        obs_buffer_off = deque(obs_buffer_off.tolist(), maxlen=self.buffer_size)
        next_obs_buffer_off = deque(next_obs_buffer_off.tolist(), maxlen=self.buffer_size)
        action_buffer_off = deque(action_buffer_off.tolist(), maxlen=self.buffer_size)
        reward_buffer_off = deque(reward_buffer_off.tolist(), maxlen=self.buffer_size)
        terminated_buffer_off = deque(terminated_buffer_off.tolist(), maxlen=self.buffer_size)

        print(f"Offline buffer size: {len(obs_buffer_off)}")
        print(f"Offline buffer reward distribution:")
        offline_rewards = np.array(reward_buffer_off)
        print(f"  Mean: {offline_rewards.mean():.3f}")
        print(f"  Std: {offline_rewards.std():.3f}")
        print(f"  Success rate: {(offline_rewards > 0.5).mean():.3f}")
        print(f"  Zero rewards: {(offline_rewards == 0).mean():.3f}")

        # import pdb; pdb.set_trace()
        try:
            while self.itr < self.num_train_iters:
                # if self.itr == 0:
                #     self.pretrain_critic(num_steps=1000)

                if self.itr % 1000 == 0:
                    print(f"Finished training iteration {self.itr} of {self.num_train_iters}")

                # Check if we should save trajectories based on frequency
                if self.should_save_trajectories():
                    self.save_buffered_trajectories()

                options_venv = [{} for _ in range(self.num_envs)]

                eval_mode = (
                    self.itr % self.val_freq == 0
                    and self.itr >= self.n_explore_steps
                    and not self.force_train
                ) or self.itr == 0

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

                # Initialize trajectory collectors for each environment
                episode_data_collectors = [
                    {'states': [], 'next_states': [], 'actions': [], 'rewards': [], 
                     'dones': [], 'interventions': [], 'takeovers': []}  # NEW: Track takeovers
                    for _ in range(self.num_envs)
                ]

                if eval_mode:
                    finished_envs = np.zeros(self.num_envs, dtype=bool)

                cnt_episode = 0
                # NEW: Track takeover statistics for logging
                total_takeovers = 0
                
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
                        # Default interventions and takeovers to zeros for eval mode
                        interventions = np.zeros(self.num_envs, dtype=np.float32)
                        takeovers = np.zeros(self.num_envs, dtype=np.float32)
                    else:
                        if self.itr < self.n_explore_steps:
                            action_venv = self.venv.action_space.sample()
                            takeovers = np.zeros(self.num_envs, dtype=np.float32)
                            interventions = np.zeros(self.num_envs, dtype=np.float32)
                        else:
                            with torch.no_grad():
                                output = self.agent.act(prev_obs_venv, eval_mode=False)
                                samples = output["actions"]
                                interventions = output.get("interventions", np.zeros(self.num_envs, dtype=np.float32))
                                takeovers = output.get("takeovers", np.zeros(self.num_envs, dtype=np.float32))
                                if 'rewards' in output:
                                    agent_reward_venv = output['rewards']
                            action_venv = samples[:, : self.act_steps]
                        
                        # NEW: Count takeovers for logging
                        total_takeovers += np.sum(takeovers)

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

                    for i in range(self.num_envs):
                        next_obs = info_venv[i]["final_obs"]["state"] if done_venv[i] else obs_venv["state"][i]
                        episode_data_collectors[i]['states'].append(prev_obs_venv["state"][i])
                        episode_data_collectors[i]['next_states'].append(next_obs)
                        episode_data_collectors[i]['actions'].append(action_venv[i])
                        episode_data_collectors[i]['rewards'].append((reward_venv[i] * self.scale_reward_factor).item())
                        episode_data_collectors[i]['dones'].append(done_venv[i])
                        episode_data_collectors[i]['interventions'].append(interventions[i])
                        episode_data_collectors[i]['takeovers'].append(takeovers[i])  # NEW: Store takeovers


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
                        # # Buffer any truncated trajectories if dataset saving is enabled and it's a full episode
                        # if self.save_dataset and episode_buffers is not None and not eval_mode and len(episode_buffers[env_ind]['states']) > 1:
                        #     # Apply the same filtering criteria as for episode rewards
                        #     env_steps = np.where(firsts_trajs[:, env_ind] == 1)[0]
                        #     is_full_episode = len(env_steps) >= 2 and (env_steps[-1] - env_steps[-2]) > 1
                            
                        #     if is_full_episode:
                        #         self.buffer_trajectory(episode_buffers[env_ind])

                # Summarize episode reward
                episodes_start_end = []
                for env_ind in range(self.num_envs):
                    env_steps = np.where(firsts_trajs[:, env_ind] == 1)[0]
                    for i in range(len(env_steps) - 1):
                        start = env_steps[i]
                        end = env_steps[i + 1]
                        if end - start > 1:
                            episodes_start_end.append((env_ind, start, end - 1))
                
                if not eval_mode:
                    for i in range(self.num_envs):
                        # Get episodes for this environment
                        env_episodes = [(start, end) for env_ind, start, end in episodes_start_end if env_ind == i]
                        
                        for start, end in env_episodes:
                            # Extract all valid steps for this episode
                            episode_length = min(len(episode_data_collectors[i]['states']), end - start + 1)
                            valid_steps = []
                            
                            for step_idx in range(episode_length):
                                step_data = {
                                    'state': episode_data_collectors[i]['states'][step_idx],
                                    'next_state': episode_data_collectors[i]['next_states'][step_idx],
                                    'action': episode_data_collectors[i]['actions'][step_idx],
                                    'reward': episode_data_collectors[i]['rewards'][step_idx],
                                    'done': episode_data_collectors[i]['dones'][step_idx],
                                    'intervention': episode_data_collectors[i]['interventions'][step_idx],
                                    'takeover': episode_data_collectors[i]['takeovers'][step_idx]  # NEW: Include takeover info
                                }
                                valid_steps.append(step_data)
                            
                            valid_rewards = [step['reward'] for step in valid_steps]
                            if self.reward_processor is not None:
                                # TODO: make this generic for any hindsight reward fn
                                # processed_rewards = densify_rewards([valid_rewards], pre_intervention_steps=self.pre_intervention_steps)[0]
                                processed_rewards = self.reward_processor.process([valid_rewards])[0]
                                for step, processed_reward in zip(valid_steps, processed_rewards):
                                    step['reward'] = processed_reward
                            
                            # NEW: Apply takeover terminal state logic
                            if self.takeover_terminal_state:
                                for step in valid_steps:
                                    if step['takeover'] == 1.0:
                                        step['done'] = True  # Mark takeover as terminal
                            
                            # Add processed steps to buffers
                            for step in valid_steps:
                                # Add to main buffers
                                obs_buffer.append(step['state'])
                                next_obs_buffer.append(step['next_state'])
                                action_buffer.append(step['action'])
                                reward_buffer.append(step['reward'])
                                terminated_buffer.append(step['done'])
                                
                                # If intervention, also add to offline buffers (a la HIL-SERL)
                                if step['intervention'] == 1.0:
                                    obs_buffer_off.append(step['state'])
                                    next_obs_buffer_off.append(step['next_state'])
                                    action_buffer_off.append(step['action'])
                                    reward_buffer_off.append(step['reward'])
                                    terminated_buffer_off.append(step['done'])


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
                    
                    with torch.no_grad():
                        # Expert actions
                        q_expert = self.agent.model.get_q_value({"state": obs_b}, actions_b).mean()

                        # Sample actions from current policy
                        policy_dist = self.agent.model.get_policy_dist({"state": obs_b})
                        a_policy = policy_dist.rsample()
                        q_policy = self.agent.model.get_q_value({"state": obs_b}, a_policy).mean()

                        wandb.log({
                            "q_expert_action": q_expert.item(),
                            "q_policy_action": q_policy.item()
                        }, step=self.itr)

                    # Update actor once with the final batch
                    loss_actor = self.agent.model.loss_actor(
                        {"state": obs_b},
                        alpha,
                    )



                    
                    # Log actor entropy
                    with torch.no_grad():
                        dist = self.agent.model.get_policy_dist({"state": obs_b})
                        entropy = dist.entropy().mean()
                        
                        # Get mean and std correctly from the network
                        mean, std = self.agent.model.network({"state": obs_b})
                        
                        wandb.log({
                            "actor_entropy": entropy.item(),
                            "policy_std_debug": std.mean().item(),
                        }, step=self.itr)

                    # Log critic Q-values
                    with torch.no_grad():
                        q_values = self.agent.model.get_q_value({"state": obs_b}, actions_b)
                        wandb.log({"avg_q_value": q_values.mean().item()}, step=self.itr)
                    
                    # Compare policy actions to expert actions
                    with torch.no_grad():
                        policy_actions = self.agent.model.forward({"state": obs_b}, deterministic=True)[0]
                        action_diff = torch.norm(policy_actions - actions_b, dim=1).mean()
                        
                        wandb.log({
                            "policy_vs_expert_action_diff": action_diff.item(),
                            "policy_action_std": policy_actions.std().item(),
                            "expert_action_std": actions_b.std().item(),
                        }, step=self.itr)
                    
                    with torch.no_grad():
                        # Log actor std
                        if hasattr(dist, 'scale'):
                            log_std = dist.scale.log()
                            wandb.log({
                                "actor_log_std_mean": log_std.mean().item(),
                                "actor_log_std_std": log_std.std().item()
                            }, step=self.itr)

                        # Estimate advantage
                        with torch.enable_grad():
                            dist_for_grad = self.agent.model.get_policy_dist({"state": obs_b})
                            sampled_actions = dist_for_grad.rsample()
                            log_probs = dist_for_grad.log_prob(sampled_actions)
                            q_vals = self.agent.model.get_q_value({"state": obs_b}, sampled_actions)

                        adv = q_vals.detach() - q_vals.mean()
                        wandb.log({
                            "advantage_mean": adv.mean().item(),
                            "advantage_std": adv.std().item()
                        }, step=self.itr)
                    
                    with torch.no_grad():
                        # Action magnitude statistics (NEW)
                        sampled_actions = dist.sample()
                        wandb.log({
                            "action_magnitude_mean": sampled_actions.abs().mean().item(),
                            "action_magnitude_std": sampled_actions.std().item(),
                        }, step=self.itr)

                    # Add KL penalty if enabled
                    if self.use_kl_loss:
                        # dist_current = self.agent.model.get_policy_dist({"state": obs_b})
                        # dist_ref = self.actor_pretrained.get_policy_dist({"state": obs_b})

                        # kl_loss = kl_divergence(dist_current, dist_ref).mean()

                        obs_kl = {"state": obs_b_off}
                        dist_current = self.agent.model.get_policy_dist(obs_kl)
                        dist_ref = self.actor_pretrained.get_policy_dist(obs_kl)
                        kl_loss = kl_divergence(dist_current, dist_ref).mean()

                        kl_coef = min(1.0, max(0.0, self.kl_coef * (1 - step / self.kl_coef_anneal_iters)))

                        loss_actor += kl_coef * kl_loss
                        # loss_actor += self.kl_coef * kl_loss

                        if self.use_wandb:
                            wandb.log({ "kl_loss_train": kl_loss.item(), }, step=self.itr)
                    
                    # ===== Extra Logging: Q-function Disagreement =====
                    # 🔍 Q-function disagreement (standard deviation across ensemble critics)
                    # Replace existing disagreement logging with:
                    with torch.no_grad():
                        individual_qs = torch.vmap(self.agent.model.critic_wrapper, in_dims=(0, 0, None))(
                            self.agent.model.ensemble_params, 
                            self.agent.model.ensemble_buffers, 
                            ({"state": obs_b}, actions_b)
                        )
                        
                        if isinstance(individual_qs, tuple):
                            individual_qs = torch.min(individual_qs[0], individual_qs[1])
                        
                        q_disagreement = individual_qs.std(dim=0).mean().item()
                        wandb.log({"q_function_disagreement": q_disagreement}, step=self.itr)


                    # ===== Extra Logging: Fixed Batch KL Divergence (Optional) =====
                    # Only run this once (e.g., at itr==0) to save a fixed batch
                    if self.itr == 0:
                        self.fixed_kl_obs = {"state": obs_b_off[:128].clone()}


                            
                    self.actor_optimizer.zero_grad()
                    loss_actor.backward()

                    # if hasattr(self.agent.model.network, "logvar"):
                    #     print("logvar values:", self.agent.model.network.logvar.data.cpu().numpy())



                    # Compute and log gradient norm before clipping
                    grad_norm = compute_grad_norm(self.agent.model.network.parameters())
                    wandb.log({"actor_grad_norm": grad_norm}, step=self.itr)

                    if self.max_grad_norm is not None:
                        torch.nn.utils.clip_grad_norm_(
                            self.agent.model.network.parameters(), self.max_grad_norm
                        )
                    self.actor_optimizer.step()

                    # 3. Update tracked_std buffer for logging
                    if hasattr(self.agent.model.network, "learn_fixed_std") and self.agent.model.network.learn_fixed_std:
                        tracked_std = torch.exp(0.5 * self.agent.model.network.logvar.detach())
                        self.agent.model.network.tracked_std.copy_(tracked_std)

                        # Optional: log for monitoring
                        wandb.log({"tracked_std_mean": tracked_std.mean().item()}, step=self.itr)
                        wandb.log({"tracked_std_std": tracked_std.std().item()}, step=self.itr)


                    # Update temperature parameter
                    self.log_alpha_optimizer.zero_grad()
                    loss_alpha = self.agent.model.loss_temperature(
                        {"state": obs_b},
                        self.log_alpha.exp(),  # with grad
                        self.target_entropy,
                    )
                    loss_alpha.backward()
                    self.log_alpha_optimizer.step()

                    wandb.log({
                        "offline_buffer_size": len(obs_buffer_off),
                        "online_buffer_size": len(obs_buffer),
                    }, step=self.itr)

                    # with torch.no_grad():
                    #     self.log_alpha.data = torch.clamp(self.log_alpha.data, np.log(0.01), np.log(1.0))
                    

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
                if (self.itr % self.log_freq == 0 and self.itr > self.n_explore_steps) or self.itr == 0:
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
                        eval_metrics = {
                            "success_rate": success_rate,
                            "avg_episode_reward": avg_episode_reward,
                            "avg_best_reward": avg_best_reward,
                            "num_episodes": num_episode_finished,
                        }
                        self._log_to_tensorboard(eval_metrics, self.itr, is_eval=True)
                        run_results[-1]["eval_success_rate"] = success_rate
                        run_results[-1]["eval_episode_reward"] = avg_episode_reward
                        run_results[-1]["eval_best_reward"] = avg_best_reward
                    else:
                        log.info(
                            f"{self.itr}: step {cnt_train_step:8d} | loss actor {loss_actor:8.4f} | loss critic {loss_critic:8.4f} | reward {avg_episode_reward:8.4f} | alpha {alpha:8.4f} | takeovers {total_takeovers} | t:{time:8.4f}"
                        )
                        # Log takeover count - already tracked as total_takeovers
                        num_takeovers = total_takeovers

                        if self.use_wandb:
                            log_dict = {
                                "total env step": cnt_train_step,
                                "loss - actor": loss_actor,
                                "loss - critic": loss_critic,
                                "entropy coeff": alpha,
                                "avg episode reward - train": avg_episode_reward,
                                "num episode - train": num_episode_finished,
                                "takeovers - train": num_takeovers,
                            }
                            
                            # If saving dataset, add trajectory counts
                            if self.save_dataset:
                                log_dict["total_trajectories_saved"] = self.total_episodes_saved
                                log_dict["trajectories_in_buffer"] = len(self.trajectory_buffer)
                                
                            # NEW: Log takeover terminal state information
                            if self.takeover_terminal_state:
                                log_dict["takeover_terminal_state_enabled"] = 1
                                
                            wandb.log(log_dict, step=self.itr, commit=True)
                            
                        train_metrics = {
                            "total_env_step": cnt_train_step,
                            "loss_actor": loss_actor.item() if hasattr(loss_actor, 'item') else loss_actor,
                            "loss_critic": loss_critic.item() if hasattr(loss_critic, 'item') else loss_critic,
                            "entropy_coeff": alpha,
                            "avg_episode_reward": avg_episode_reward,
                            "num_episodes": num_episode_finished,
                            "takeovers": num_takeovers,
                            "time_per_iteration": time,
                            "actor_grad_norm": grad_norm,
                        }
                        
                        # Add buffer sizes to training metrics
                        train_metrics["offline_buffer_size"] = len(obs_buffer_off)
                        train_metrics["online_buffer_size"] = len(obs_buffer)
                        
                        # If saving dataset, add trajectory counts
                        if self.save_dataset:
                            train_metrics["total_trajectories_saved"] = self.total_episodes_saved
                            train_metrics["trajectories_in_buffer"] = len(self.trajectory_buffer)
                        
                        # Add KL loss if enabled
                        if self.use_kl_loss:
                            train_metrics["kl_loss"] = kl_loss.item() if hasattr(kl_loss, 'item') else kl_loss
                        
                        self._log_to_tensorboard(train_metrics, self.itr, is_eval=False)
                            
                        run_results[-1]["train_episode_reward"] = avg_episode_reward
                    with open(self.result_path, "wb") as f:
                        pickle.dump(run_results, f)
                self.itr += 1
                
        except KeyboardInterrupt:
            log.info("Training interrupted by user. Saving buffered trajectories...")
            if self.save_dataset and self.trajectory_buffer:
                self.save_buffered_trajectories()
        except Exception as e:
            log.error(f"Error during training: {e}")
            if self.save_dataset and self.trajectory_buffer:
                log.info("Attempting to save buffered trajectories before exiting...")
                self.save_buffered_trajectories()
            raise
        finally:
            # Save any remaining buffered trajectories at the end of training
            if self.save_dataset and self.trajectory_buffer:
                log.info(f"Saving {len(self.trajectory_buffer)} remaining buffered trajectories...")
                self.save_buffered_trajectories()
            
            # NEW: Close TensorBoard writer when training is complete
            if self.use_tensorboard and self.tensorboard_writer is not None:
                self.tensorboard_writer.close()
                log.info("TensorBoard logging completed and writer closed.")
            
            # Final dataset metadata if saving enabled
            if self.save_dataset and self.dataset_file_path and os.path.exists(self.dataset_file_path):
                try:
                    with h5py.File(self.dataset_file_path, 'a') as f:
                        f.attrs['training_end_time'] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        f.attrs['total_episodes'] = str(self.total_episodes_saved)
                        f.attrs['final_iteration'] = str(self.itr)
                        f.attrs['takeover_terminal_state_final'] = str(self.takeover_terminal_state)  # NEW: Final state
                except Exception as e:
                    log.error(f"Failed to write final metadata to dataset: {e}")