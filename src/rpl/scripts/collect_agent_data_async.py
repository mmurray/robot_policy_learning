import os
import h5py
import numpy as np
import torch
import collections # Added for type checking in logging
from PIL import Image  # For image resizing

from rpl.utils.config_utils import load_config, instantiate
from rpl.utils.gym_utils import make_async_vector_env, reset_venv_all
from rpl.utils.gym_utils.video_writer import AsyncVectorEnvVideoWriter
# Import the helper function from the specified path
from rpl.utils.obs_utils import prepare_agent_input_from_observation


np.set_printoptions(precision=4, suppress=True)


def main():
    print("Starting main collection script.")
    cfg = load_config()

    env = instantiate(cfg.env)
    agent = instantiate(cfg.agent, env=env)

    multistep = cfg.horizon_steps > 1
    venv = make_async_vector_env(env, cfg.env, cfg.num_envs, multistep, cfg.cond_steps, cfg.horizon_steps)

    os.makedirs(cfg.collection.output, exist_ok=True)
    filename = f"{cfg.collection.output}/{cfg.collection.collection_name}.hdf5"
    
    # Get observation processors configuration (default to empty dict)
    obs_processors = cfg.collection.get('obs_processors', {})
    print(f"Observation processors configured: {list(obs_processors.keys()) if obs_processors else 'None'}")

    collect_data(
        venv,
        agent,
        cfg.collection.num_episodes,
        cfg.collection.max_steps,
        filename,
        cfg.agent.version,
        cfg.device,
        obs_processors=obs_processors,
        render=cfg.render,
        save_videos=cfg.collection.get('save_videos', None),
        video_output_dir=os.path.join(cfg.collection.output, "videos"),
    )

    if hasattr(env, 'close') and callable(env.close):
        env.close()

    if hasattr(venv, 'close') and callable(venv.close):
        print("Closing vectorized environment (venv)...")
        venv.close()
        print("Vectorized environment (venv) closed.")

    print("Main collection script finished.")

def process_observation_value(key, value, processor):
    """
    Process an observation value using the given processor.
    
    Args:
        key: The observation key
        value: The observation value (numpy array)
        processor: The processor object with a .process(value) method
        
    Returns:
        Processed value
    """
    try:
        return processor.process(value)
    except Exception as e:
        print(f"Warning: Failed to process observation '{key}' with processor: {e}")
        return value  # Return original value if processing fails

def collect_data(venv, agent, num_episodes, max_steps, filename, policy_version, device,
                 obs_processors=None, render=False, save_videos=None, video_output_dir=None):

    if obs_processors is None:
        obs_processors = {}
    
    save_all_videos = save_videos == 'all'
    save_failed_videos = save_videos == 'failures'
    video_writer = None

    if save_all_videos or save_failed_videos:
        os.makedirs(video_output_dir, exist_ok=True)
        video_writer = AsyncVectorEnvVideoWriter(video_output_dir)

    observation_keys = None
    observation_shapes = {}
    observation_dtypes = {}

    with h5py.File(filename, 'w') as f:
        f.attrs['policy_version'] = policy_version

        if obs_processors:
            proc_grp = f.create_group('obs_processors_config')
            for key in obs_processors.keys():
                proc_grp.attrs[key] = str(type(obs_processors[key]).__name__)

        num_envs = venv.num_envs
        episodes_collected = 0

        print(f"Starting collection for {num_episodes} episodes across {num_envs} envs")

        while episodes_collected < num_episodes:
            prev_obs_venv = reset_venv_all(venv)
            agent.reset(prev_obs_venv)

            if observation_keys is None:
                if isinstance(prev_obs_venv, (dict, collections.OrderedDict)):
                    observation_keys = list(prev_obs_venv.keys())
                    print(f"Discovered observation keys: {observation_keys}")
                    for key in observation_keys:
                        sample_obs = prev_obs_venv[key][0]
                        if key in obs_processors:
                            sample_obs = process_observation_value(key, sample_obs, obs_processors[key])
                        observation_shapes[key] = sample_obs.shape
                        observation_dtypes[key] = sample_obs.dtype
                        print(f"  {key}: shape={sample_obs.shape}, dtype={sample_obs.dtype}")
                elif isinstance(prev_obs_venv, np.ndarray):
                    observation_keys = ['observation']
                    sample_obs = prev_obs_venv[0]
                    observation_shapes['observation'] = sample_obs.shape
                    observation_dtypes['observation'] = sample_obs.dtype
                    print(f"Single array observation: shape={sample_obs.shape}, dtype={sample_obs.dtype}")
                else:
                    raise ValueError(f"Unhandled observation type: {type(prev_obs_venv)}")

            active = [True for _ in range(num_envs)]

            episode_buffers = []
            for _ in range(num_envs):
                buffer = {
                    'actions': [], 
                    'rewards': [], 
                    'dones': [], 
                    'interventions': [],
                    'observations': {}
                }
                for key in observation_keys:
                    buffer['observations'][key] = []
                episode_buffers.append(buffer)

            episode_skipped = False

            for step in range(max_steps):
                if step % 10 == 0:
                    print(f"Collection: Processed step {step} of {max_steps}")

                if all(not a for a in active):
                    print(f"All environments in current batch finished, collected {episodes_collected}/{num_episodes} episodes so far")
                    break

                if render:
                    venv.call_sync('render', indices=[0])

                action_data = agent.act(prev_obs_venv)
                actions = action_data['actions']
                
                # Check for skip request from agent
                if action_data.get('skip_episode', False):
                    print(f"[SKIP] Skipping episode at step {step}")
                    # Discard video data for all active environments
                    if video_writer:
                        for i in range(num_envs):
                            if active[i]:
                                video_writer.discard_episode(i)
                    episode_skipped = True
                    break

                idle_flags = action_data.get('idle', [False] * actions.shape[0])  # new flag support

                if 'interventions' in action_data:
                    interventions = action_data['interventions']
                else:
                    interventions = np.zeros((actions.shape[0],), dtype=np.uint8)

                for i in range(num_envs):
                    if not active[i] or idle_flags[i]:
                        actions[i] = np.zeros_like(actions[i])

                obs_venv, reward_venv, terminated_venv, truncated_venv, info_venv = venv.step(actions)

                if video_writer:
                    frames = venv.call_sync('render', indices=None)
                    for i, frame_data in enumerate(frames):
                        frame = frame_data[0] if isinstance(frame_data, tuple) and len(frame_data) > 0 else frame_data
                        if active[i]:
                            video_writer.add_frame(i, frame)

                reward_array = np.atleast_1d(reward_venv)
                terminated_array = np.atleast_1d(terminated_venv)
                truncated_array = np.atleast_1d(truncated_venv)

                for i in range(num_envs):
                    if not active[i]:
                        continue

                    if idle_flags[i] and not (terminated_array[i] or truncated_array[i]):
                        print(f"[WARN] Skipping step due to idle agent")
                        continue  # ⛔️ skip saving this step if agent was idle

                    if isinstance(prev_obs_venv, (dict, collections.OrderedDict)):
                        for obs_key in observation_keys:
                            if obs_key in prev_obs_venv:
                                obs_value = prev_obs_venv[obs_key][i][-1]
                                if obs_key in obs_processors:
                                    obs_value = process_observation_value(obs_key, obs_value, obs_processors[obs_key])
                                if obs_value.dtype == np.float64:
                                    obs_value = obs_value.astype(np.float32)
                                elif obs_value.dtype in [np.int64, np.int32]:
                                    obs_value = obs_value.astype(np.int32)
                                elif obs_value.dtype == np.uint64:
                                    obs_value = obs_value.astype(np.uint32)
                                episode_buffers[i]['observations'][obs_key].append(obs_value)
                            else:
                                print(f"Warning: Expected observation key '{obs_key}' not found in step {step}")
                    elif isinstance(prev_obs_venv, np.ndarray):
                        obs_value = prev_obs_venv[i]
                        if 'observation' in obs_processors:
                            obs_value = process_observation_value('observation', obs_value, obs_processors['observation'])
                        if obs_value.dtype == np.float64:
                            obs_value = obs_value.astype(np.float32)
                        elif obs_value.dtype in [np.int64, np.int32]:
                            obs_value = obs_value.astype(np.int32)
                        elif obs_value.dtype == np.uint64:
                            obs_value = obs_value.astype(np.uint32)
                        episode_buffers[i]['observations']['observation'].append(obs_value)

                    episode_buffers[i]['actions'].append(actions[i])
                    episode_buffers[i]['interventions'].append(interventions[i])
                    episode_buffers[i]['rewards'].append(reward_array[i])
                    episode_buffers[i]['dones'].append(terminated_array[i] or truncated_array[i])

                    if terminated_array[i] or truncated_array[i]:
                        grp = f.create_group(f'episode_{episodes_collected}')
                        obs_grp = grp.create_group('observations')
                        for obs_key in observation_keys:
                            if episode_buffers[i]['observations'][obs_key]:
                                obs_array = np.stack(episode_buffers[i]['observations'][obs_key], axis=0)
                                obs_grp.create_dataset(obs_key, data=obs_array)
                        grp.create_dataset('actions', data=np.vstack(episode_buffers[i]['actions']).astype(np.float32))
                        grp.create_dataset('rewards', data=np.array(episode_buffers[i]['rewards'], dtype=np.float32))
                        grp.create_dataset('interventions', data=np.vstack(episode_buffers[i]['interventions']).astype(np.uint8))
                        grp.create_dataset('dones', data=np.array(episode_buffers[i]['dones'], dtype=bool))

                        if video_writer:
                            total_reward = np.sum(episode_buffers[i]['rewards'])
                            success = info_venv[i].get("is_success", total_reward > 0)
                            outcome = "success" if success else "failure"
                            should_save = save_all_videos or (save_failed_videos and not success)
                            if should_save:
                                video_writer.save_episode(i, episodes_collected, outcome)
                            else:
                                video_writer.discard_episode(i)

                        active[i] = False
                        episodes_collected += 1

                        new_buffer = {
                            'actions': [], 
                            'rewards': [], 
                            'dones': [], 
                            'interventions': [],
                            'observations': {}
                        }
                        for key in observation_keys:
                            new_buffer['observations'][key] = []
                        episode_buffers[i] = new_buffer

                        if episodes_collected >= num_episodes:
                            print(f"Collected {num_episodes} episodes, stopping collection.")
                            if video_writer: video_writer.close_all_videos()
                            return

                prev_obs_venv = obs_venv

            # If episode was skipped, don't save any data from the buffers
            if episode_skipped:
                print(f"[SKIP] Episode skipped, continuing to next episode...")
                continue

        if video_writer:
            video_writer.close_all_videos()


if __name__ == '__main__':
    main()