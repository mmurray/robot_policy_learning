import sys
import logging

import hydra
from omegaconf import OmegaConf


OmegaConf.register_new_resolver("eval", eval, replace=True)

try:
    from furniture_bench.envs.observation import DEFAULT_STATE_OBS
    OmegaConf.register_new_resolver("resolve_state_obs", lambda: DEFAULT_STATE_OBS)
except:
    pass

def load_config(overrides=None):
    if overrides is None:
        overrides = sys.argv[1:]  # Skip the script name in sys.argv[0]
    hydra.initialize(version_base=None, config_path='../../../conf')
    cfg = hydra.compose(config_name="config", overrides=overrides)
    print(OmegaConf.to_yaml(cfg))

    # Set log level
    numeric_level = getattr(logging, cfg.logging.upper(), None)
    if not isinstance(numeric_level, int):
        raise Exception(f"Invalid log level: {cfg.logging}")
    logging.basicConfig(level=numeric_level)

    return cfg

def load_config_from_file(filename):
    return OmegaConf.load(filename)

def save_config(cfg, filename):
    OmegaConf.save(config=cfg, f=filename)

def instantiate(config, *args, **kwargs):
    obj = hydra.utils.instantiate(config, *args, **kwargs)
    if hasattr(obj, '__configure__'):
        obj.__configure__(config)
    return obj
