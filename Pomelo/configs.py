"""Access to the Hydra configs of Pomelo (Pomelo/configs) from Python (outside of a @hydra.main script)."""
import os
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = Path(__file__).resolve().parent / "configs"
os.environ.setdefault("POMELO_ROOT", str(REPO_ROOT))            # root_dir of the configs (the data, the logs)
if not OmegaConf.has_resolver("div"):                          # ${div:a,b} = a / b, e.g. 1 Angstrom / sigma_data
    OmegaConf.register_new_resolver("div", lambda a, b: float(a) / float(b))


def compose(config_name: str = "train", overrides=()) -> DictConfig:
    """a config of Pomelo/configs with Hydra override strings"""
    from hydra import compose as hydra_compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    if GlobalHydra.instance().is_initialized():
        return hydra_compose(config_name=config_name, overrides=list(overrides))
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        return hydra_compose(config_name=config_name, overrides=list(overrides))


def model_config(name: str = "base", overrides=()) -> DictConfig:
    """configs/model/<name>.yaml ("base", "tiny"), resolved in the training config; overrides e.g. ["model.decoder.blocks_conf=12"]"""
    return compose("train", [f"model={name}", *overrides]).model


def to_dict(cfg) -> dict:
    """a plain dict of a (resolved) config"""
    return OmegaConf.to_container(cfg, resolve=True) if isinstance(cfg, DictConfig) else dict(cfg)
