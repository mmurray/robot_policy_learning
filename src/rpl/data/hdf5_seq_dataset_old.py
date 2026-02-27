from collections import namedtuple
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

class HDF5StitchedSequenceDataset(Dataset):
    def __init__(self, file_paths, horizon_steps=4, cond_steps=1,
                 max_n_episodes=10000, device="cuda:0", interventions_only=False):
        """
        Initialize the dataset with multiple HDF5 file paths.

        Args:
            file_paths (list of str): List of HDF5 file paths.
            horizon_steps (int): Number of steps in each trajectory slice.
            cond_steps (int): Number of conditioning steps.
            max_n_episodes (int): Maximum number of episodes to load from all files combined.
            device (str): Device for tensors (e.g., "cuda:0" or "cpu").
            interventions_only (bool): Whether to include only timesteps where expert intervened.
        """
        self.horizon_steps = horizon_steps
        self.cond_steps = cond_steps
        self.device = device
        self.max_n_episodes = max_n_episodes
        self.file_paths = file_paths
        self.interventions_only = interventions_only

        self._load_data()

    def _load_data(self):
        self.traj_lengths = []
        self.states = []
        self.actions = []
        self.rewards = []
        self.dones = []
        self.interventions = []

        episodes_loaded = 0

        for file_path in self.file_paths:
            with h5py.File(file_path, 'r') as f:
                num_episodes_in_file = len(f.keys())

                for i in range(num_episodes_in_file):
                    if episodes_loaded >= self.max_n_episodes:
                        break

                    episode_key = f'episode_{i}'
                    states = f[episode_key]['states'][:]
                    actions = f[episode_key]['actions'][:]
                    rewards = f[episode_key]['rewards'][:]
                    dones = f[episode_key]['dones'][:] if 'dones' in f[episode_key] else np.zeros_like(rewards)
                    interventions = f[episode_key]['interventions'][:] if 'interventions' in f[episode_key] else np.zeros_like(rewards)

                    self.traj_lengths.append(states.shape[0])
                    self.states.append(torch.from_numpy(states).float())
                    self.actions.append(torch.from_numpy(actions).float())
                    self.rewards.append(torch.from_numpy(rewards).float())
                    self.dones.append(torch.from_numpy(dones).float())
                    self.interventions.append(torch.from_numpy(interventions).float())

                    episodes_loaded += 1

        self.states = torch.cat(self.states).to(self.device)
        self.actions = torch.cat(self.actions).to(self.device)
        self.rewards = torch.cat(self.rewards).to(self.device)
        self.dones = torch.cat(self.dones).to(self.device)
        self.interventions = torch.cat(self.interventions).to(self.device)

        self.indices = self._make_indices(self.traj_lengths, self.horizon_steps, self.interventions)

    def _make_indices(self, traj_lengths, horizon_steps, interventions):
        indices = []
        cur_traj_index = 0
        for traj_length in traj_lengths:
            max_start = cur_traj_index + traj_length - horizon_steps
            for i in range(cur_traj_index, max_start + 1):
                if self.interventions_only:
                    if interventions[i:i + horizon_steps].sum() == 0:
                        continue
                indices.append((i, i - cur_traj_index))
            cur_traj_index += traj_length
        return indices

    def __getitem__(self, idx):
        start, num_before_start = self.indices[idx]
        end = start + self.horizon_steps

        states = self.states[(start - num_before_start):(start + 1)]
        actions = self.actions[start:end]
        rewards = self.rewards[start:end]
        next_states = self.states[start + 1:end + 1]
        dones = self.dones[start:end]

        if next_states.shape[0] < actions.shape[0]:
            padding = torch.zeros((actions.shape[0] - next_states.shape[0], *next_states.shape[1:]), device=self.device)
            next_states = torch.cat((next_states, padding), dim=0)

        states = torch.stack([
            states[max(num_before_start - t, 0)] for t in reversed(range(self.cond_steps))
        ])

        conditions = {'state': states}
        next_conditions = {'state': next_states}

        return conditions, actions, rewards, next_conditions, dones

    def __len__(self):
        return len(self.indices)

Transition = namedtuple("Transition", "actions conditions rewards dones")
TransitionWithReturn = namedtuple("Transition", "actions conditions rewards dones reward_to_gos")

class HDF5StitchedQLearningDataset(Dataset):
    def __init__(self, file_paths, horizon_steps=4, cond_steps=1, max_n_episodes=10000,
                 discount_factor=1.0, get_mc_return=False, device="cuda:0"):
        self.horizon_steps = horizon_steps
        self.cond_steps = cond_steps
        self.device = device
        self.discount_factor = discount_factor
        self.get_mc_return = get_mc_return

        self._load_data(file_paths, max_n_episodes)

    def _load_data(self, file_paths, max_n_episodes):
        self.traj_lengths = []
        self.states = []
        self.actions = []
        self.rewards = []
        self.dones = []

        episodes_loaded = 0

        for file_path in file_paths:
            with h5py.File(file_path, 'r') as f:
                for ep_key in f.keys():
                    if episodes_loaded >= max_n_episodes:
                        break
                    ep = f[ep_key]
                    states = ep['states'][:]
                    actions = ep['actions'][:]
                    rewards = ep['rewards'][:]
                    dones = ep['dones'][:] if 'dones' in ep else np.zeros_like(rewards)

                    self.traj_lengths.append(len(states))
                    self.states.append(torch.from_numpy(states).float())
                    self.actions.append(torch.from_numpy(actions).float())
                    self.rewards.append(torch.from_numpy(rewards).float())
                    self.dones.append(torch.from_numpy(dones).float())

                    episodes_loaded += 1


        self.states = torch.cat(self.states).to(self.device)
        self.actions = torch.cat(self.actions).to(self.device)
        self.rewards = torch.cat(self.rewards).to(self.device)
        self.dones = torch.cat(self.dones).to(self.device)

        self.indices = self._make_indices(self.traj_lengths, self.horizon_steps)

        if self.get_mc_return:
            self._compute_reward_to_go()

    def _make_indices(self, traj_lengths, horizon_steps):
        indices = []
        num_skip = 0
        cur_traj_index = 0
        for traj_len in traj_lengths:
            max_start = cur_traj_index + traj_len - horizon_steps
            if not self.dones[cur_traj_index + traj_len - 1]:
                max_start -= 1
                num_skip += 1
            indices.extend([
                (i, i - cur_traj_index) for i in range(cur_traj_index, max_start + 1)
            ])
            cur_traj_index += traj_len
        print(f"Number of transitions skipped due to truncation: {num_skip}")
        return indices

    def _compute_reward_to_go(self):
        self.reward_to_go = torch.zeros_like(self.rewards)
        cumulative_traj_length = np.cumsum(self.traj_lengths)
        prev = 0
        for end in tqdm(cumulative_traj_length, desc="Computing reward-to-go"):
            traj_rewards = self.rewards[prev:end]
            rtg = torch.zeros_like(traj_rewards)
            running_total = 0
            for t in reversed(range(len(traj_rewards))):
                running_total = traj_rewards[t] + self.discount_factor * running_total
                rtg[t] = running_total
            self.reward_to_go[prev:end] = rtg
            prev = end

    def __getitem__(self, idx):
        start, num_before_start = self.indices[idx]
        end = start + self.horizon_steps

        states = self.states[(start - num_before_start):(start + 1)]
        actions = self.actions[start:end]
        rewards = self.rewards[start:(start + 1)]
        dones = self.dones[start:(start + 1)]

        next_states = self.states[start + 1:end + 1]
        if next_states.shape[0] < actions.shape[0]:
            pad = torch.zeros((actions.shape[0] - next_states.shape[0], *next_states.shape[1:]), device=self.device)
            next_states = torch.cat((next_states, pad), dim=0)

        stacked_state = torch.stack([
            states[max(num_before_start - t, 0)] for t in reversed(range(self.cond_steps))
        ])
        stacked_next_state = torch.stack([
            next_states[min(t, next_states.shape[0] - 1)] for t in range(self.cond_steps)
        ])

        conditions = {"state": stacked_state, "next_state": stacked_next_state}

        if self.get_mc_return:
            reward_to_gos = self.reward_to_go[start:(start + 1)]
            return TransitionWithReturn(actions, conditions, rewards, dones, reward_to_gos)
        else:
            return Transition(actions, conditions, rewards, dones)

    def __len__(self):
        return len(self.indices)
