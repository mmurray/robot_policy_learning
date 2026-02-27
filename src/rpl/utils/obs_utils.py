
import collections # Added for OrderedDict type hint in helper

from rpl.utils.gym_utils.video_writer import AsyncVectorEnvVideoWriter
import torch
import numpy as np


def apply_observation_processors(processors, obs_dict):
    """Applies processor functions to cond keys if present."""
    if processors is None:
        return obs_dict
    return {k: processors[k](v) if k in processors else v for k, v in obs_dict.items()}


def prepare_agent_input_from_observation(prev_obs_venv, device, concatenate_goal_to_state_vector=True):
    """
    Processes the environment observation to prepare the input dictionary for the agent.

    Args:
        prev_obs_venv (dict, collections.OrderedDict, or np.ndarray): The observation
                                     from the vectorized environment.
        device (torch.device): The device to move the final 'state' tensor to.
        concatenate_goal_to_state_vector (bool): If True and observation is vector-based 'state'
                                                 with a 'desired_goal', they will be concatenated
                                                 for cond['state']. If False, or if obs is pixel-based,
                                                 'state' and 'desired_goal' are kept separate in cond.

    Returns:
        dict: The 'cond' dictionary containing processed observations for the agent.
              Typically includes 'state' (as a torch.Tensor) and potentially
              'desired_goal', 'achieved_goal' (as np.ndarrays).
    """
    cond = {}
    processed_observation_np = None

    if isinstance(prev_obs_venv, (dict, collections.OrderedDict)):
        # Handle goal information if present
        if "desired_goal" in prev_obs_venv:
            cond["desired_goal"] = prev_obs_venv["desired_goal"]
        if "achieved_goal" in prev_obs_venv:
            cond["achieved_goal"] = prev_obs_venv["achieved_goal"]

    #     base_obs_for_agent_input_np = None
    #     is_pixel_observation = False

    #     # Determine the primary observation component
    #     if "d405_rgb" in prev_obs_venv:
    #         base_obs_for_agent_input_np = prev_obs_venv["d405_rgb"]
    #         is_pixel_observation = True
    #     elif "state" in prev_obs_venv:
    #         base_obs_for_agent_input_np = prev_obs_venv["state"]
    #     # Add other known pixel keys if necessary, e.g.:
    #     # elif "pixels" in prev_obs_venv:
    #     #     base_obs_for_agent_input_np = prev_obs_venv["pixels"]
    #     #     is_pixel_observation = True
    #     else:
    #         # Fallback: if no standard keys, check for a single non-goal key
    #         non_goal_keys = [k for k in prev_obs_venv.keys() if k not in ["desired_goal", "achieved_goal"]]
    #         if len(non_goal_keys) == 1:
    #             key = non_goal_keys[0]
    #             base_obs_for_agent_input_np = prev_obs_venv[key]
    #             print(f"Warning: Using single non-goal key '{key}' from dict observation as agent input base.")
    #             # Basic heuristic to guess if it's pixel data
    #             if any(substr in key.lower() for substr in ["rgb", "image", "pixel", "d405"]):
    #                 is_pixel_observation = True
    #         else:
    #             # If still no base observation identified
    #             if "desired_goal" in cond:
    #                 raise ValueError(
    #                     f"Goal-conditioned env: Obs dict missing primary key ('state', 'd405_rgb', etc.) "
    #                     f"or too many ambiguous keys. Keys: {list(prev_obs_venv.keys())}"
    #                 )
    #             else:
    #                 raise ValueError(
    #                     f"Obs dict missing primary key ('state', 'd405_rgb', etc.) "
    #                     f"or too many ambiguous keys. Keys: {list(prev_obs_venv.keys())}"
    #                 )
        
    #     if base_obs_for_agent_input_np is None: # Should be caught above, but as a safeguard
    #         raise ValueError("Failed to extract base observation component from dictionary.")

    #     # Concatenation logic
    #     # Concatenate if:
    #     # 1. Not a pixel observation
    #     # 2. The base observation came from the "state" key
    #     # 3. A "desired_goal" is present in the cond dictionary
    #     # 4. The concatenate_goal_to_state_vector flag is True
    #     if (not is_pixel_observation and
    #             "state" in prev_obs_venv and
    #             base_obs_for_agent_input_np is prev_obs_venv.get("state") and # Ensure it was the 'state' key
    #             "desired_goal" in cond and
    #             concatenate_goal_to_state_vector):
    #         processed_observation_np = np.concatenate([base_obs_for_agent_input_np, cond["desired_goal"]], axis=-1)
    #     else:
    #         processed_observation_np = base_obs_for_agent_input_np

    # elif isinstance(prev_obs_venv, np.ndarray):
    #     processed_observation_np = prev_obs_venv
    # else:
    #     raise ValueError(f"Unhandled observation type: {type(prev_obs_venv)}. Expected dict, OrderedDict, or np.ndarray.")

    # if processed_observation_np is None:
    #     raise ValueError("Critical error: processed_observation_np is None after all checks.")

    # cond["state"] = torch.from_numpy(processed_observation_np).float().to(device)
    return cond