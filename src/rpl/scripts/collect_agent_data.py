import os
import h5py
import numpy as np

from rpl.utils.config_utils import load_config, instantiate

def main(cfg):
    os.makedirs(cfg.collection.output, exist_ok=True)

    env = instantiate(cfg.env)
    agent = instantiate(cfg.agent, env=env)
    multistep = cfg.horizon_steps > 1
    filename = f"{cfg.collection.output}/{cfg.collection.collection_name}.hdf5"
    collect_data(env, agent, cfg.collection.num_episodes, cfg.collection.max_steps, filename, cfg.agent.version, cfg.render, multistep)
    env.close()

def _batch_obs(obs, multistep=False):
    """Add batch dimension (and time dimension for multi-step agents).

    Single-step: {k: (D,)} -> {k: (1, D)}
    Multi-step:  {k: (D,)} -> {k: (1, 1, D)}
    """
    batched = {k: v[np.newaxis] for k, v in obs.items()}
    if multistep:
        batched = {k: v[:, np.newaxis] for k, v in batched.items()}
    return batched

def collect_data(env, agent, num_episodes, max_steps, filename, policy_version, render, multistep=False):
    """
    Collects data from the environment using the specified agent and saves it in an HDF5 file.
    """
    with h5py.File(filename, 'w') as f:
        f.attrs['policy_version'] = policy_version
        for episode in range(num_episodes):
            states, actions, rewards, dones = [], [], [], []
            obs, info = env.reset()
            obs_batched = _batch_obs(obs, multistep)
            agent.reset(obs_batched)

            print(f"Starting episode {episode}")
            for step in range(max_steps):
                if render:
                    env.render()

                result = agent.act(obs_batched)
                action = result['actions'][0]  # unbatch: (1, [T,] D) -> ([T,] D)

                if action.ndim == 2:
                    # Multi-step: iterate over time steps
                    for a in action:
                        states.append(obs['state'].flatten())
                        actions.append(a)
                        next_obs, reward, terminated, truncated, info = env.step(a)
                        done = terminated or truncated
                        rewards.append(reward)
                        dones.append(done)
                        obs = next_obs
                        if done:
                            break
                else:
                    states.append(obs['state'].flatten())
                    actions.append(action)
                    next_obs, reward, terminated, truncated, info = env.step(action)
                    done = terminated or truncated
                    rewards.append(reward)
                    dones.append(done)
                    obs = next_obs

                obs_batched = _batch_obs(obs, multistep)

                if done:
                    break

            grp = f.create_group(f'episode_{episode}')
            grp.create_dataset('states', data=np.vstack(states).astype(np.float32))
            grp.create_dataset('actions', data=np.vstack(actions).astype(np.float32))
            grp.create_dataset('rewards', data=np.array(rewards, dtype=np.float32))
            grp.create_dataset('dones', data=np.array(dones, dtype=np.bool_))

if __name__ == '__main__':
    cfg = load_config()
    main(cfg)
