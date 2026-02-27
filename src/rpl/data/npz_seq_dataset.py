"""
Dataset for loading DPPO/DSRL-format npz data.

Mirrors DPPO's StitchedSequenceDataset from dppo/agent/dataset/sequence.py.
Loads states/actions from npz with fields: states, actions, rewards, traj_lengths.
All data is expected to be pre-normalized to [-1, 1].
"""

import logging
import numpy as np
import torch
from torch.utils.data import Dataset

log = logging.getLogger(__name__)


class NpzSequenceDataset(Dataset):
    """Load states/actions from npz format (DPPO/DSRL style).

    The npz file should contain:
        - states: (N, obs_dim) - all timesteps concatenated
        - actions: (N, action_dim)
        - traj_lengths: (num_episodes,) - length of each trajectory

    Each sample returns (conditions, actions, rewards, next_obs, dones) matching
    the interface expected by BCTrainer.
    """

    def __init__(self, dataset_path, horizon_steps=4, cond_steps=1,
                 max_n_episodes=10000, device="cuda:0"):
        self.horizon_steps = horizon_steps
        self.cond_steps = cond_steps
        self.device = device
        self.obs_keys = ["state"]
        self.action_mean = None
        self.action_std = None

        # Load dataset to CPU (DataLoader workers can't access CUDA tensors)
        dataset = np.load(dataset_path, allow_pickle=False)
        traj_lengths = dataset["traj_lengths"][:max_n_episodes]
        total_num_steps = int(np.sum(traj_lengths))

        self.states = (
            torch.from_numpy(dataset["states"][:total_num_steps]).float()
        )
        self.actions = (
            torch.from_numpy(dataset["actions"][:total_num_steps]).float()
        )

        # Build sampling indices
        self.indices = self._make_indices(traj_lengths, horizon_steps)

        log.info(f"Loaded npz dataset from {dataset_path}")
        log.info(f"Episodes: {min(max_n_episodes, len(traj_lengths))}, "
                 f"Timesteps: {total_num_steps}, Samples: {len(self.indices)}")
        log.info(f"States: {self.states.shape}, Actions: {self.actions.shape}")

    def _make_indices(self, traj_lengths, horizon_steps):
        """Build index of valid (start, num_before_start) pairs across trajectories."""
        indices = []
        cur_traj_index = 0
        for traj_length in traj_lengths:
            max_start = cur_traj_index + traj_length - horizon_steps
            indices += [
                (i, i - cur_traj_index) for i in range(cur_traj_index, max_start + 1)
            ]
            cur_traj_index += traj_length
        return indices

    def __getitem__(self, idx):
        start, num_before_start = self.indices[idx]
        end = start + self.horizon_steps

        # Get conditioning states (cond_steps history, more recent at the end)
        states_window = self.states[(start - num_before_start):(start + 1)]
        states = torch.stack([
            states_window[max(num_before_start - t, 0)]
            for t in reversed(range(self.cond_steps))
        ])
        conditions = {"state": states}

        # Action chunk
        actions = self.actions[start:end]

        # Dummy rewards, next_obs, dones (not used for BC pretraining)
        rewards = torch.zeros(self.horizon_steps)
        next_obs = {"state": torch.zeros_like(states)}
        dones = torch.zeros(self.horizon_steps)

        return conditions, actions, rewards, next_obs, dones

    def __len__(self):
        return len(self.indices)
