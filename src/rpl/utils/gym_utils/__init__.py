import os
import json
import logging
import numpy as np

try:
    from collections.abc import Iterable
except ImportError:
    Iterable = (tuple, list)

from .async_vector_env import AsyncVectorEnv
import hydra
from omegaconf import DictConfig

from rpl.envs.wrappers.multi_step import MultiStep

def make_env(cfg: DictConfig, multistep=False, num_obs_steps=1, num_action_steps=1, reset_within_step=False):
    def _env_fn():
        env = hydra.utils.instantiate(cfg)
        if multistep:
            env = MultiStep(env, num_obs_steps, num_action_steps, reset_within_step=reset_within_step)
        return env
    return _env_fn


def make_async_vector_env(env, cfg, num_envs=4, multistep=False, num_obs_steps=1, num_action_steps=1, reset_within_step=False):
    env_fns = [make_env(cfg, multistep, num_obs_steps, num_action_steps, reset_within_step) for _ in range(num_envs)]
    vec_env = AsyncVectorEnv(env_fns)

    return vec_env


def reset_venv_all(venv, verbose=False, options_venv=None, **kwargs):
    if options_venv is None:
        options_venv = [
            {k: v for k, v in kwargs.items()} for _ in range(venv.num_envs)
        ]
    obs_venv = venv.reset_arg(options_list=options_venv)
    # convert to OrderedDict if obs_venv is a list of dict
    if isinstance(obs_venv, list):
        obs_venv = {
            key: np.stack([obs_venv[i][key] for i in range(venv.num_envs)])
            for key in obs_venv[0].keys()
        }
    if verbose:
        for index in range(venv.num_envs):
            logging.info(
                f"<-- Reset environment {index} with options {options_venv[index]}"
            )
    return obs_venv


def reset_venv(venv, env_ind, verbose=False):
    task = {}
    obs = venv.reset_one_arg(env_ind=env_ind, options=task)
    if verbose:
        logging.info(f"<-- Reset environment {env_ind} with task {task}")
    return obs


def set_venv_seeds(venv, seed):
    venv.seed(
        [seed + i for i in range(venv.num_envs)]
    )

def render_venv_all(venv):
    venv.call_async('render', mode='rgb_array')
    results = venv.call_wait()
    return results
