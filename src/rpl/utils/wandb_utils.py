import wandb
from omegaconf import OmegaConf

def initialize_wandb(cfg):
    if not cfg.use_wandb:
        return

    try:
        config = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=False)
    except Exception:
        config = OmegaConf.to_container(cfg, resolve=False)

    wandb.init(
        entity=cfg.wandb.entity,
        project=cfg.wandb.project,
        name=cfg.wandb.run,
        config=config,
    )