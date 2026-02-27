import numpy as np

from rpl.utils.config_utils import load_config, instantiate

def main():
    cfg = load_config()
    env = instantiate(cfg.env)

    # If the agent config references an expert_agent, instantiate it separately
    # with env (Hydra's recursive instantiation can't pass env to nested agents)
    if hasattr(cfg.agent, 'expert_agent') and cfg.agent.expert_agent is not None:
        from omegaconf import OmegaConf
        expert_agent = instantiate(cfg.agent.expert_agent, env=env)
        agent_cfg = OmegaConf.to_container(cfg.agent, resolve=True)
        del agent_cfg['expert_agent']
        agent_cfg = OmegaConf.create(agent_cfg)
        agent = instantiate(agent_cfg, env=env, expert_agent=expert_agent)
    else:
        agent = instantiate(cfg.agent, env=env)
    multistep = cfg.horizon_steps > 1
    run_evaluation(agent, env, cfg.eval.num_episodes, cfg.eval.max_steps, cfg.render, multistep)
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

def run_evaluation(agent, env, num_episodes, max_steps, render, multistep=False):
    """
    Run the agent against the environment for a given number of episodes and max steps per episode.
    """
    total_rewards = []
    for episode in range(num_episodes):
        observation, info = env.reset()
        obs_batched = _batch_obs(observation, multistep)
        agent.reset(obs_batched)
        episode_reward = 0
        for step in range(max_steps):
            if render:
                env.render()
            result = agent.act(obs_batched)
            actions = result['actions'][0]  # unbatch: (1, [T,] D) -> ([T,] D)

            # Log intervention events from synthetic intervention agents
            if 'interventions' in result:
                int_val = result['interventions'][0] if hasattr(result['interventions'], '__getitem__') else result['interventions']
                if int_val > 0:
                    takeover = 0
                    if 'takeovers' in result:
                        takeover = result['takeovers'][0] if hasattr(result['takeovers'], '__getitem__') else result['takeovers']
                    if takeover > 0:
                        print(f"  [TAKEOVER] step={step} expert taking control")
                    else:
                        print(f"  [INTERVENING] step={step} using expert")

            done = False
            if actions.ndim == 2:
                # Multi-step: iterate over time steps
                for a in actions:
                    observation, reward, terminated, truncated, info = env.step(a)
                    episode_reward += reward
                    done = terminated or truncated
                    if done:
                        break
            else:
                # Single-step
                observation, reward, terminated, truncated, info = env.step(actions)
                episode_reward += reward
                done = terminated or truncated
            obs_batched = _batch_obs(observation, multistep)
            if done:
                break
        total_rewards.append(episode_reward)
        print(f"Episode {episode + 1}: Reward = {episode_reward}")
    average_reward = sum(total_rewards) / num_episodes
    print(f"Average Reward: {average_reward}")

if __name__ == '__main__':
    main()
