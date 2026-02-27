from collections import namedtuple
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm import tqdm


class HDF5StitchedSequenceDataset(Dataset):
    def __init__(self, file_paths, horizon_steps=4, cond_steps=1,
                 max_n_episodes=10000, device="cpu", interventions_only=False,
                 obs_keys=None, obs_processors=None,
                 action_mean=None, action_std=None):
        """
        Args:
            file_paths (list of str): List of HDF5 file paths.
            horizon_steps (int): Number of prediction steps.
            cond_steps (int): Number of conditioning steps.
            max_n_episodes (int): Cap on how many episodes to load.
            device (str): Device to load tensors onto.
            interventions_only (bool): If True, skip timesteps without intervention.
            obs_keys (list of str): Keys to load into observations. Default is ["state"].
            obs_processors (dict): Optional mapping from key -> processor callable.
        """
        self.horizon_steps = horizon_steps
        self.cond_steps = cond_steps
        self.device = device
        self.max_n_episodes = max_n_episodes
        self.file_paths = file_paths
        self.interventions_only = interventions_only

        self.obs_keys = obs_keys or ["state"]
        self.obs_processors = obs_processors or {}

        self.file_handles = {}
        self.episode_map = {}

        self.action_mean = (
            torch.tensor(action_mean, dtype=torch.float32).to(device)
            if action_mean is not None else None
        )
        self.action_std = (
            torch.tensor(action_std, dtype=torch.float32).to(device)
            if action_std is not None else None
        )

        self._index_data()

    def _index_data(self):
        self.traj_lengths = []
        self.traj_info = []
        self.interventions_index = []

        episodes_loaded = 0
        total_timesteps = 0

        for file_idx, file_path in enumerate(self.file_paths):
            with h5py.File(file_path, 'r') as f:
                for episode_key in list(f.keys()):
                    if episodes_loaded >= self.max_n_episodes:
                        break

                    if not episode_key.startswith("episode_"):
                        continue

                    # Check if we have observations group or legacy states
                    if "observations" in f[episode_key]:
                        # New structure - get length from any observation key
                        available_obs_keys = list(f[episode_key]["observations"].keys())
                        if available_obs_keys:
                            episode_len = f[episode_key]["observations"][available_obs_keys[0]].shape[0]
                        else:
                            print(f"Warning: No observation keys found in {episode_key}")
                            continue
                    elif "states" in f[episode_key]:
                        # Legacy structure
                        episode_len = f[episode_key]["states"].shape[0]
                    else:
                        print(f"Warning: Neither observations nor states found in {episode_key}")
                        continue

                    self.traj_lengths.append(episode_len)
                    self.traj_info.append((file_idx, episode_key, total_timesteps))

                    if "interventions" in f[episode_key]:
                        interventions = f[episode_key]["interventions"][:]
                    else:
                        interventions = np.zeros(episode_len, dtype=np.float32)

                    self.interventions_index.append(torch.from_numpy(interventions).float())

                    total_timesteps += episode_len
                    episodes_loaded += 1

        self.interventions_index = torch.cat(self.interventions_index) if self.interventions_index else torch.zeros(total_timesteps)
        self.timestep_to_episode = {}
        start_idx = 0
        for ep_idx, length in enumerate(self.traj_lengths):
            for t in range(length):
                self.timestep_to_episode[start_idx + t] = (ep_idx, t)
            start_idx += length
        self.indices = self._make_indices(self.traj_lengths, self.horizon_steps, self.interventions_index)

    def _make_indices(self, traj_lengths, horizon_steps, interventions):
        indices = []
        cur_traj_index = 0
        filtered_count = 0
        total_candidates = 0

        for traj_len in traj_lengths:
            max_start = cur_traj_index + traj_len - horizon_steps
            for i in range(cur_traj_index, max_start + 1):
                total_candidates += 1
                if self.interventions_only and interventions[i:i + horizon_steps].sum() == 0:
                    continue
                # if hasattr(self, "_is_zero_action") and self._is_zero_action(i):
                #     filtered_count += 1
                #     continue
                indices.append((i, i - cur_traj_index))
            cur_traj_index += traj_len

        kept_count = len(indices)
        # print(f"[Dataset] Filtered {filtered_count} of {total_candidates} candidate samples due to near-zero actions. Kept {kept_count}.")
        return indices



    def _get_file_handle(self, file_idx):
        if file_idx not in self.file_handles:
            self.file_handles[file_idx] = h5py.File(self.file_paths[file_idx], 'r')
        return self.file_handles[file_idx]

    def _get_episode_data(self, timestep, field, length=1, obs_key=None):
        ep_idx, rel_pos = self.timestep_to_episode[timestep]
        file_idx, episode_key, _ = self.traj_info[ep_idx]
        f = self._get_file_handle(file_idx)

        start = rel_pos
        end = min(rel_pos + length, self.traj_lengths[ep_idx])
        
        if field == "observations" and obs_key is not None:
            # Handle new observation structure
            if "observations" in f[episode_key] and obs_key in f[episode_key]["observations"]:
                data = f[episode_key]["observations"][obs_key][start:end]
            elif obs_key == "state" and "states" in f[episode_key]:
                # Fallback to legacy states if looking for state
                data = f[episode_key]["states"][start:end]
            else:
                raise KeyError(f"Observation key '{obs_key}' not found in episode {episode_key}")
        else:
            # Handle regular fields (actions, rewards, etc.)
            data = f[episode_key][field][start:end]
        
        return torch.from_numpy(data).float()

    # def _is_zero_action(self, timestep, threshold=1e-3, ignore_dims=[2]):
    #     actions = self._get_episode_data(timestep, "actions", length=self.horizon_steps)
    #     # Clone to avoid modifying original tensor
    #     actions = actions.clone()

    #     # Zero out ignored dimensions
    #     actions[:, ignore_dims] = 0.0

    #     # If all remaining elements are near-zero, mark as idle
    #     is_idle = (actions.abs() < threshold).all()
    #     return is_idle



    def __getitem__(self, idx):
        start, num_before_start = self.indices[idx]
        end = start + self.horizon_steps

        observations = {}
        for key in self.obs_keys:
            frames = []
            for t in reversed(range(self.cond_steps)):
                cond_time = max(start - num_before_start - t, start - num_before_start)
                data = self._get_episode_data(cond_time, "observations", obs_key=key)
                frames.append(data)

            stacked = torch.cat(frames, dim=0)

            if key in self.obs_processors:
                stacked = self.obs_processors[key].process(stacked)

            observations[key] = stacked

        actions = torch.cat([self._get_episode_data(t, "actions") for t in range(start, end)])
        rewards = torch.cat([self._get_episode_data(t, "rewards") for t in range(start, end)])

        # In your dataset class, temporarily insert this debug line near _get_episode_data or __getitem__
        dones_list = []
        for t in range(start, end):
            ep_idx, rel_pos = self.timestep_to_episode[t]
            file_idx, episode_key, _ = self.traj_info[ep_idx]
            f = self._get_file_handle(file_idx)
            if "dones" in f[episode_key]:
                dones = f[episode_key]["dones"][rel_pos:rel_pos+1]
                dones_list.append(torch.from_numpy(dones).float())
            else:
                dones_list.append(torch.zeros(1))
        dones = torch.cat(dones_list)

        # Load next observations for all keys
        next_obs = {}
        for key in self.obs_keys:
            next_obs_list = []
            for t in range(start, end):
                ep_idx, rel_pos = self.timestep_to_episode[t]
                next_rel_pos = rel_pos + 1
                file_idx, episode_key, _ = self.traj_info[ep_idx]
                f = self._get_file_handle(file_idx)
                
                if next_rel_pos < self.traj_lengths[ep_idx]:
                    try:
                        # Try new observation structure first
                        if "observations" in f[episode_key] and key in f[episode_key]["observations"]:
                            next_obs_data = f[episode_key]["observations"][key][next_rel_pos:next_rel_pos + 1]
                        elif key == "state" and "states" in f[episode_key]:
                            # Fallback to legacy states
                            next_obs_data = f[episode_key]["states"][next_rel_pos:next_rel_pos + 1]
                        else:
                            raise KeyError(f"Observation key '{key}' not found")
                        
                        next_obs_list.append(torch.from_numpy(next_obs_data).float())
                    except KeyError:
                        # If key doesn't exist, get shape from current timestep and use zeros
                        try:
                            if "observations" in f[episode_key] and key in f[episode_key]["observations"]:
                                shape = f[episode_key]["observations"][key][0].shape
                            elif key == "state" and "states" in f[episode_key]:
                                shape = f[episode_key]["states"][0].shape
                            else:
                                print(f"Warning: Cannot determine shape for key '{key}', using zeros(1)")
                                shape = (1,)
                        except:
                            shape = (1,)
                        next_obs_list.append(torch.zeros((1,) + shape))
                else:
                    # Pad with zeros at episode end
                    try:
                        if "observations" in f[episode_key] and key in f[episode_key]["observations"]:
                            shape = f[episode_key]["observations"][key][0].shape
                        elif key == "state" and "states" in f[episode_key]:
                            shape = f[episode_key]["states"][0].shape
                        else:
                            shape = (1,)
                    except:
                        shape = (1,)
                    next_obs_list.append(torch.zeros((1,) + shape))
            
            next_obs_tensor = torch.cat(next_obs_list)
            
            # Ensure same length as actions
            if next_obs_tensor.shape[0] < actions.shape[0]:
                pad_shape = (actions.shape[0] - next_obs_tensor.shape[0],) + next_obs_tensor.shape[1:]
                pad = torch.zeros(pad_shape)
                next_obs_tensor = torch.cat([next_obs_tensor, pad], dim=0)
            
            next_obs[key] = next_obs_tensor

        return observations, actions, rewards, next_obs, dones

    def __len__(self):
        return len(self.indices)

    def close(self):
        for handle in self.file_handles.values():
            handle.close()
        self.file_handles = {}

    def __del__(self):
        self.close()



Transition = namedtuple("Transition", "actions observations rewards dones")
TransitionWithReturn = namedtuple("Transition", "actions observations rewards dones reward_to_gos")
class HDF5StitchedQLearningDataset(Dataset):
    def __init__(self, file_paths, horizon_steps=4, cond_steps=1, max_n_episodes=10000,
                 discount_factor=1.0, get_mc_return=False, device="cpu",
                 obs_keys=None, obs_processors=None,
                 reward_propagation=False, reward_spread_steps=None, propagation_discount=1.0,
                 reward_processor=None):
        self.horizon_steps = horizon_steps
        self.cond_steps = cond_steps
        self.device = device
        self.discount_factor = discount_factor
        self.get_mc_return = get_mc_return
        self.file_paths = file_paths

        self.reward_propagation = reward_propagation
        self.reward_spread_steps = reward_spread_steps if reward_spread_steps is not None else horizon_steps
        self.propagation_discount = propagation_discount

        # New densification parameters
        self.reward_processor = reward_processor

        self.obs_keys = obs_keys or ["state"]
        self.obs_processors = obs_processors or {}

        self.file_handles = {}
        self.episode_map = {}

        self._index_data(max_n_episodes)

        if self.get_mc_return:
            self._precompute_reward_to_go_index()

    def _index_data(self, max_n_episodes):
        self.traj_lengths = []
        self.traj_info = []
        self.total_timesteps = 0
        self.dones_index = []

        episodes_loaded = 0
        for file_idx, file_path in enumerate(self.file_paths):
            with h5py.File(file_path, 'r') as f:
                for ep_key in f.keys():
                    if episodes_loaded >= max_n_episodes:
                        break
                    if not ep_key.startswith("episode_"):
                        continue

                    ep = f[ep_key]

                    if "observations" in ep:
                        obs_keys = list(ep["observations"].keys())
                        if obs_keys:
                            ep_len = ep["observations"][obs_keys[0]].shape[0]
                        else:
                            continue
                    elif "states" in ep:
                        ep_len = ep["states"].shape[0]
                    else:
                        continue

                    self.traj_lengths.append(ep_len)
                    self.traj_info.append((file_idx, ep_key, self.total_timesteps))

                    dones = ep["dones"][:] if "dones" in ep else np.zeros(ep_len)
                    self.dones_index.append(torch.from_numpy(dones).float())

                    self.total_timesteps += ep_len
                    episodes_loaded += 1

        self.dones_index = torch.cat(self.dones_index) if self.dones_index else torch.zeros(self.total_timesteps)

        self.timestep_to_episode = {}
        start = 0
        for ep_idx, length in enumerate(self.traj_lengths):
            for t in range(length):
                self.timestep_to_episode[start + t] = (ep_idx, t)
            start += length

        self.indices = self._make_indices()
        print(f"Created {len(self.indices)} valid Q-learning transitions")

        if self.reward_propagation or self.reward_processor is not None:
            self.processed_rewards = {}
            self._preprocess_rewards()

    def _make_indices(self):
        """Create indices for sequences of horizon_steps length"""
        indices = []
        cur_idx = 0
        
        for ep_idx, length in enumerate(self.traj_lengths):
            # For each episode, create sequences of horizon_steps
            # Make sure we have enough steps remaining for a full sequence
            max_start = length - self.horizon_steps
            for t in range(max_start + 1):
                timestep = cur_idx + t
                indices.append((timestep, t))  # (global_timestep, relative_position_in_episode)
            cur_idx += length
            
        return indices
    
    def _preprocess_rewards(self):
        """Preprocess rewards with optional propagation and/or densification"""
        if self.reward_propagation:
            print(f"🔄 Preprocessing rewards with propagation (reward_spread_steps={self.reward_spread_steps})...")
        if self.reward_processor is not None:
            print(f"🔄 Preprocessing rewards...")
        
        episodes_with_rewards = 0
        total_episodes = 0
        
        for ep_idx in range(len(self.traj_info)):
            file_idx, ep_key, _ = self.traj_info[ep_idx]
            f = self._get_file_handle(file_idx)
            
            # Get original rewards
            original_rewards = f[ep_key]["rewards"][:]
            episode_length = len(original_rewards)
            total_episodes += 1
            
            # Start with original rewards
            processed_rewards = original_rewards.copy()
            
            # Apply densification first if enabled
            if self.reward_processor is not None:
                # Apply densify_rewards function (assumed to be imported)
                densified = self.reward_processor.process([processed_rewards])
                processed_rewards = densified[0]
            
            # Apply propagation if enabled
            if self.reward_propagation:
                # Check if episode has reward at the end
                if episode_length > 0 and original_rewards[-1] > 0:
                    episodes_with_rewards += 1
                    final_reward = original_rewards[-1]
                    
                    # Propagate backwards for reward_spread_steps
                    start_idx = max(0, episode_length - self.reward_spread_steps)
                    
                    for i in range(start_idx, episode_length):
                        if self.propagation_discount == 1.0:
                            # No discounting - all steps get full reward
                            processed_rewards[i] = final_reward
                        else:
                            # Discount based on distance from end
                            steps_to_end = episode_length - 1 - i
                            discounted_reward = final_reward * (self.propagation_discount ** steps_to_end)
                            processed_rewards[i] = discounted_reward
            
            # Store the processed rewards
            self.processed_rewards[(file_idx, ep_key)] = processed_rewards
        
        if self.reward_propagation:
            print(f"✅ Processed {total_episodes} episodes, {episodes_with_rewards} had end rewards")
            if episodes_with_rewards > 0:
                print(f"📈 Propagated rewards backwards by {self.reward_spread_steps} steps")
        
        if self.reward_processor is not None:
            print(f"✅ Applied reward processor to {total_episodes} episodes")

    def _get_file_handle(self, file_idx):
        if file_idx not in self.file_handles:
            self.file_handles[file_idx] = h5py.File(self.file_paths[file_idx], 'r')
        return self.file_handles[file_idx]

    def _get_episode_data(self, timestep, field, length=1, obs_key=None):
        """Modified to use processed rewards when reward processing is enabled"""
        ep_idx, rel_pos = self.timestep_to_episode[timestep]
        file_idx, ep_key, _ = self.traj_info[ep_idx]
        f = self._get_file_handle(file_idx)
        
        # Handle episode boundaries properly
        episode_length = self.traj_lengths[ep_idx]
        start = rel_pos
        end = min(rel_pos + length, episode_length)
        actual_length = end - start

        if field == "rewards" and (self.reward_propagation or self.reward_processor is not None):
            # Use preprocessed rewards (either propagated, densified, or both)
            processed = self.processed_rewards[(file_idx, ep_key)]
            data = processed[start:end]
        elif field == "observations" and obs_key:
            if "observations" in f[ep_key] and obs_key in f[ep_key]["observations"]:
                data = f[ep_key]["observations"][obs_key][start:end]
            elif obs_key == "state" and "states" in f[ep_key]:
                data = f[ep_key]["states"][start:end]
            else:
                raise KeyError(f"Missing key '{obs_key}' in {ep_key}")
        else:
            data = f[ep_key][field][start:end]
            
        # Pad with zeros if we requested more data than available
        if actual_length < length and field in ["actions", "rewards"]:
            pad_shape = list(data.shape)
            pad_shape[0] = length - actual_length
            if field == "actions":
                padding = np.zeros(pad_shape, dtype=data.dtype)
            else:  # rewards
                padding = np.zeros(pad_shape, dtype=data.dtype)
            data = np.concatenate([data, padding], axis=0)

        return torch.from_numpy(data).float()

    def _precompute_reward_to_go_index(self):
        self.episode_rewards = []
        for ep_idx in range(len(self.traj_info)):
            file_idx, ep_key, _ = self.traj_info[ep_idx]
            
            # Use processed rewards if available, otherwise use original rewards
            if (self.reward_propagation or self.reward_processor is not None) and (file_idx, ep_key) in self.processed_rewards:
                rewards = self.processed_rewards[(file_idx, ep_key)]
            else:
                f = self._get_file_handle(file_idx)
                rewards = f[ep_key]["rewards"][:]
            
            self.episode_rewards.append(rewards)

    def _compute_reward_to_go(self, episode_idx, rel_pos):
        rewards = self.episode_rewards[episode_idx]
        rtg, discount = 0.0, 1.0
        for t in range(rel_pos, len(rewards)):
            rtg += discount * rewards[t]
            discount *= self.discount_factor
        return rtg

    def __getitem__(self, idx):
        timestep, rel_pos = self.indices[idx]
        
        # Get conditioning observations (similar to sequence dataset)
        observations = {}
        for key in self.obs_keys:
            frames = []
            for t in reversed(range(self.cond_steps)):
                cond_time = max(timestep - t, timestep)  # Don't go before episode start
                data = self._get_episode_data(cond_time, "observations", obs_key=key)
                frames.append(data)
            
            stacked = torch.cat(frames, dim=0)
            
            if key in self.obs_processors:
                stacked = self.obs_processors[key].process(stacked)
            
            observations[key] = stacked

        # Get sequences of actions, rewards, dones for horizon_steps
        actions = torch.cat([self._get_episode_data(timestep + t, "actions") 
                           for t in range(self.horizon_steps)])
        rewards = self._get_episode_data(timestep, "rewards", length=1)  # Only first reward
        dones = self.dones_index[timestep:timestep + 1]                  # Only first done

        # Get next observations for the sequence
        next_obs = {}
        for key in self.obs_keys:
            next_frames = []
            for t in reversed(range(self.cond_steps)):  # Use cond_steps, not horizon_steps
                try:
                    # Get next observation at the same conditioning structure
                    next_cond_time = max(timestep + 1 - t, timestep + 1)
                    data = self._get_episode_data(next_cond_time, "observations", obs_key=key)
                    if key in self.obs_processors:
                        data = self.obs_processors[key].process(data)
                    next_frames.append(data)
                except:
                    # Handle episode boundaries with zero padding
                    shape = (6,)  # Your state dimension
                    zero_data = torch.zeros((1,) + shape)
                    if key in self.obs_processors:
                        zero_data = self.obs_processors[key].process(zero_data)
                    next_frames.append(zero_data)
            
            next_obs[f"next_{key}"] = torch.cat(next_frames, dim=0)  # Shape: [cond_steps, 6]

        if self.device != "cpu":
            actions = actions.to(self.device)
            rewards = rewards.to(self.device) 
            dones = dones.to(self.device)
            observations = {k: v.to(self.device) for k, v in observations.items()}
            next_obs = {k: v.to(self.device) for k, v in next_obs.items()}

        all_obs = {**observations, **next_obs}

        if self.get_mc_return:
            ep_idx, _ = self.timestep_to_episode[timestep]
            rtg = self._compute_reward_to_go(ep_idx, rel_pos)
            rtg_tensor = torch.tensor([[rtg]], dtype=torch.float32).to(self.device)
            return TransitionWithReturn(actions, all_obs, rewards, dones, rtg_tensor)
        else:
            return Transition(actions, all_obs, rewards, dones)

    def __len__(self):
        return len(self.indices)

    def close(self):
        for h in self.file_handles.values():
            h.close()
        self.file_handles = {}

    def __del__(self):
        self.close()