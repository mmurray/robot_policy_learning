import h5py
import torch
import numpy as np
from torch.utils.data import Dataset

class InterventionClassifierDataset(Dataset):
    def __init__(
        self,
        hdf5_path,
        context=True,
        num_prev_states=2,
        num_prev_actions=2,
        use_hard_negatives=True,
        hard_negative_margin=5,
        seed=42,
    ):
        self.hdf5_path = hdf5_path
        self.num_prev_states = num_prev_states
        self.num_prev_actions = num_prev_actions
        self.use_hard_negatives = use_hard_negatives
        self.rng = np.random.RandomState(seed)
        self.samples = []

        min_required_t = max(num_prev_states, num_prev_actions)

        with h5py.File(hdf5_path, 'r') as f:
            for episode_key in f.keys():
                grp = f[episode_key]
                if 'interventions' not in grp:
                    continue

                interventions = grp['interventions'][:].flatten()
                states = grp['states'][:]
                actions = grp['actions'][:]

                if len(interventions) < min_required_t + 1:
                    continue

                binary = (interventions > 0).astype(int)
                padded = np.pad(binary, (1, 0), mode='constant')
                starts = np.where((padded[1:] == 1) & (padded[:-1] == 0))[0]
                starts = [t for t in starts if t >= min_required_t]

                # Skip episodes with no interventions
                if len(starts) == 0:
                    continue

                for t in starts:
                    self.samples.append((episode_key, t, 1))

                non_intervention = np.where(binary == 0)[0]
                non_intervention = [t for t in non_intervention if t >= min_required_t]

                # Skip if no negative samples available
                if len(non_intervention) == 0:
                    continue

                if self.use_hard_negatives:
                    hard_negatives = []
                    for t in starts:
                        for offset in range(-hard_negative_margin, hard_negative_margin + 1):
                            cand = t + offset
                            if cand >= min_required_t and cand < len(binary) and binary[cand] == 0:
                                hard_negatives.append(cand)

                    hard_negatives = list(set(hard_negatives))
                    
                    # Check if hard_negatives is empty
                    if len(hard_negatives) > 0:
                        num_hard = min(len(hard_negatives), len(starts) // 2)
                        hard_sampled = self.rng.choice(hard_negatives, size=num_hard, replace=False)
                    else:
                        hard_sampled = np.array([], dtype=int)
                        num_hard = 0

                    remaining_neg = len(starts) - num_hard
                    
                    # Make sure we have enough negative samples
                    if remaining_neg > 0:
                        easy_pool = list(set(non_intervention) - set(hard_sampled))
                        # Check if easy_pool is empty
                        if len(easy_pool) > 0:
                            # Adjust remaining_neg if not enough samples in easy_pool
                            remaining_neg = min(remaining_neg, len(easy_pool))
                            easy_sampled = self.rng.choice(easy_pool, size=remaining_neg, replace=False)
                            
                            # Combine hard and easy negatives if both exist
                            if len(hard_sampled) > 0:
                                neg_samples = np.concatenate([hard_sampled, easy_sampled])
                            else:
                                neg_samples = easy_sampled
                                
                            for t in neg_samples:
                                self.samples.append((episode_key, t, 0))
                        elif len(hard_sampled) > 0:
                            # Use just the hard samples if no easy samples
                            for t in hard_sampled:
                                self.samples.append((episode_key, t, 0))
                    elif len(hard_sampled) > 0:
                        # Use just the hard samples if remaining_neg is 0
                        for t in hard_sampled:
                            self.samples.append((episode_key, t, 0))
                else:
                    # Adjust number of negative samples if we don't have enough
                    num_neg = min(len(starts), len(non_intervention))
                    if num_neg > 0:
                        sampled_neg = self.rng.choice(non_intervention, size=num_neg, replace=False)
                        for t in sampled_neg:
                            self.samples.append((episode_key, t, 0))

        self.samples = sorted(self.samples)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        episode_key, t, label = self.samples[idx]
        with h5py.File(self.hdf5_path, 'r') as f:
            state_seq = []
            action_seq = []

            for dt in range(-self.num_prev_states, 1):
                s = f[episode_key]['states'][t + dt][...]
                s = np.asarray(s).flatten()
                state_seq.append(torch.tensor(s, dtype=torch.float32))

            for dt in range(-self.num_prev_actions, 0):
                a = f[episode_key]['actions'][t + dt][...]
                a = np.asarray(a).flatten()
                action_seq.append(torch.tensor(a, dtype=torch.float32))

            state_seq = torch.stack(state_seq, dim=0)   # shape (num_prev_states+1, state_dim)
            action_seq = (
                torch.stack(action_seq, dim=0) if self.num_prev_actions > 0 else torch.empty(0)
            )

            intervening_last = torch.tensor(
                [f[episode_key]['interventions'][t - 1] > 0], dtype=torch.float32
            )

        return state_seq, action_seq, intervening_last, torch.tensor(label, dtype=torch.float32)