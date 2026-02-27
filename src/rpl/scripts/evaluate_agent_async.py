import os
# import os
# os.environ['MUJOCO_GL'] = 'egl'
import multiprocessing
import time
from copy import deepcopy
import collections # Added for OrderedDict type hint in helper

from rpl.utils.gym_utils import make_async_vector_env, reset_venv_all
from rpl.utils.config_utils import (
    load_config,
    instantiate,
)
from rpl.utils.obs_utils import prepare_agent_input_from_observation
from rpl.utils.gym_utils.video_writer import AsyncVectorEnvVideoWriter
import torch
import numpy as np

def main():
    print("Starting main evaluation script.")
    cfg = load_config()
    env = instantiate(cfg.env)
    agent = instantiate(cfg.agent, env=env)

    multistep = cfg.horizon_steps > 1
    venv = make_async_vector_env(env, cfg.env, cfg.num_envs, multistep, cfg.cond_steps, cfg.horizon_steps)
    
    output_path = os.path.join(cfg.eval.output, cfg.eval.evaluation_name)
    os.makedirs(output_path, exist_ok=True)

    run_evaluation(
        agent,
        venv,
        cfg.num_envs,
        cfg.eval.num_episodes,
        cfg.eval.max_steps,
        cfg.act_steps,
        output_path,
        cfg.eval.best_reward_threshold_for_success,
        cfg.device, # Pass the torch device from config
        render=cfg.render,
        sparse_reward=cfg.eval.sparse_reward,
        save_videos=cfg.eval.get('save_videos', None), # Use .get for save_videos
        warmup_steps=cfg.eval.get('warmup_steps', 0),
    )

    if hasattr(env, 'close') and callable(env.close):
        env.close()
    
    if hasattr(venv, 'close') and callable(venv.close):
        print("Closing vectorized environment (venv)...")
        venv.close()
        print("Vectorized environment (venv) closed.")
    
    print("Main evaluation script finished.")


def run_evaluation(agent, venv, num_envs, num_episodes, max_steps, act_steps, output_dir,
                   best_reward_threshold_for_success, device, render=False, sparse_reward=False, save_videos=None, warmup_steps=0):
    n_steps = round(max_steps / act_steps)
    prev_obs_venv = reset_venv_all(venv)

    agent.reset(prev_obs_venv)

    # === Settling phase: apply 0 actions for N steps ===
    # for s in range(warmup_steps):
    #     zero_action = np.zeros_like(venv.single_action_space.sample())  # shape (action_dim,)
    #     zero_actions = np.stack([zero_action] * num_envs, axis=0)

    #     prev_obs_venv, _, _, _, _ = venv.step(zero_actions)

    #     if render:
    #         venv.call_sync('render', indices=[0])

    episode_rewards = [[] for _ in range(num_envs)]
    episode_done = [False for _ in range(num_envs)]
    num_completed_episodes = 0

    save_all_videos = save_videos == 'all'
    save_failed_videos = save_videos == 'failures'
    video_writer = None # Initialize video_writer to None

    if save_all_videos or save_failed_videos:
        video_dir = os.path.join(output_dir, "videos")
        os.makedirs(video_dir, exist_ok=True)
        video_writer = AsyncVectorEnvVideoWriter(video_dir)

    current_episode_idx = 0 # Tracks total episodes processed for video naming
    episode_success_flags = []
    episode_reward_totals = []

    for step in range(n_steps):
        if step % 10 == 0: 
            print(f"Evaluation: Processed step {step} of {n_steps}")

        # Check if we should terminate early
        if num_completed_episodes >= num_episodes:
            print(f"Evaluation: Early stopping — reached {num_completed_episodes} completed episodes (target: {num_episodes}).")
            break
            
        # Check if all environments are done
        if all(episode_done):
            print(f"Evaluation: Early stopping — all {num_envs} environments completed their episodes.")
            break

        if render:
            venv.call_sync('render', indices=[0])

        # Use the helper function to prepare agent input
        # You can control concatenation via a config if needed, e.g.,
        # concatenate = cfg.agent.get("concatenate_goal_to_state_vector_eval", True)
        # cond = prepare_agent_input_from_observation(prev_obs_venv, device, concatenate)
        # cond = prepare_agent_input_from_observation(prev_obs_venv, device) # Using default for concatenation

        actions_from_agent_dict = agent.act(prev_obs_venv, eval_mode=True)
        actions_for_venv = actions_from_agent_dict['actions'] 

        obs_venv, reward_venv, terminated_venv, truncated_venv, info_venv = venv.step(actions_for_venv)
        # Optional: print reward and termination for debugging
        # print(f"Step {step}: Rewards: {reward_venv}, Terminated: {terminated_venv}")


        if video_writer:
            frames = venv.call_sync('render', indices=None)
            for i, frame_data in enumerate(frames):
                frame = frame_data[0] if isinstance(frame_data, tuple) and len(frame_data) > 0 else frame_data
                if not episode_done[i]: # Only add frames for active episodes in this batch
                    video_writer.add_frame(i, frame)


        reward_array = np.atleast_1d(reward_venv)
        terminated_array = np.atleast_1d(terminated_venv)
        truncated_array = np.atleast_1d(truncated_venv)

        for i in range(num_envs):
            if not episode_done[i]:
                episode_rewards[i].append(reward_array[i])
                if terminated_array[i] or truncated_array[i]:
                    total_reward = np.sum(episode_rewards[i])
                    # For 'best_reward' in an episode, it could be max if rewards are incremental,
                    # or simply total_reward if it's a final score.
                    # Using total_reward as a proxy for success check comparison.
                    # The success condition might need more nuanced definition based on the env.
                    # Example: best_reward_in_episode = np.max(episode_rewards[i]) if episode_rewards[i] else 0
                    
                    # Determine success based on environment type or info
                    success_this_episode = False
                    if "is_success" in info_venv[i] and isinstance(info_venv[i]["is_success"], bool):
                        success_this_episode = info_venv[i]["is_success"]
                    elif sparse_reward: # For sparse reward, typically any positive final reward or a threshold
                        success_this_episode = total_reward >= best_reward_threshold_for_success
                    else: # For dense rewards, success might be defined differently
                          # The original logic was: best_reward >= best_reward_threshold_for_success * act_steps
                          # This might need adjustment. Using total_reward for now if not sparse and no info key.
                        success_this_episode = total_reward >= best_reward_threshold_for_success


                    if video_writer:
                        outcome = "success" if success_this_episode else "failure"
                        should_save_this_video = save_all_videos or (save_failed_videos and not success_this_episode)
                        if should_save_this_video:
                            video_writer.save_episode(i, current_episode_idx, outcome)
                        else:
                            video_writer.discard_episode(i) # Important to clear frames for this env_idx

                    episode_success_flags.append(success_this_episode)
                    episode_reward_totals.append(total_reward)

                    current_episode_idx += 1 # Increment for each completed episode across all envs
                    episode_done[i] = True
                    num_completed_episodes += 1
                    
                    # Reset agent state for this specific environment if it's stateful and episodic
                    # agent.reset_env(i) # This depends on your agent's API

                    # Clear rewards for the next episode in this env slot
                    episode_rewards[i] = []

                    print(f"Environment {i} completed episode {current_episode_idx}. Total completed: {num_completed_episodes}")

        prev_obs_venv = obs_venv
    
    # Ensure all videos are closed/processed if loop finishes
    # if video_writer:
    #     video_writer.close_all_videos()

    num_finished_eval_episodes = len(episode_success_flags)

    if num_finished_eval_episodes == 0:
        print("[WARNING] Evaluation: No episode completed within the allowed steps!")
        avg_episode_reward = 0.0
        success_rate = 0.0
    else:
        success_flags_np = np.array(episode_success_flags)
        reward_totals_np = np.array(episode_reward_totals)

        success_rate = np.mean(success_flags_np) if len(success_flags_np) > 0 else 0.0
        avg_episode_reward = np.mean(reward_totals_np) if len(reward_totals_np) > 0 else 0.0
        # avg_best_reward was previously same as avg_episode_reward, using total reward for consistency
        # If you track max reward per episode separately, you can calculate avg_max_reward_per_episode

    print(
        f"Evaluation Summary: num_episode_completed={num_finished_eval_episodes:4d} | success_rate={success_rate:8.4f} | "
        f"avg_episode_reward={avg_episode_reward:8.4f}"
    )

    result_path = os.path.join(output_dir, 'eval_results.npz')
    print(f"Saving evaluation summary to {result_path}")
    np.savez(
        result_path,
        num_episode_completed=num_finished_eval_episodes,
        eval_success_rate=success_rate,
        eval_avg_episode_reward=avg_episode_reward,
    )


if __name__ == '__main__':
    main()