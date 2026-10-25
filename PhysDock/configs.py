"""Access to the Hydra configs in <repo>/configs from Python (outside of a @hydra.main script).

The configs of the two models are apart: configs/physdock/{model/, features, data, loss, global}.yaml and configs/pomelo/{model/, features, data, loss,
global}.yaml, composed by configs/train_physdock.yaml / configs/train_pomelo.yaml (each adds its own tree to the search path); configs/trainer/ is shared,
configs/{infer,redocking,screening}.yaml are PhysDock's."""
import os
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs"
os.environ.setdefault("PHYSDOCK_ROOT", str(REPO_ROOT))          # root_dir of the configs
if not OmegaConf.has_resolver("div"):                          # ${div:a,b} = a / b, e.g. 1 Angstrom / sigma_data
    OmegaConf.register_new_resolver("div", lambda a, b: float(a) / float(b))


def compose(config_name: str, overrides=()) -> DictConfig:
    """Compose a config of configs/ (e.g. "train_physdock", "train_pomelo", "infer") with Hydra override strings."""
    from hydra import compose as hydra_compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    if GlobalHydra.instance().is_initialized():                 # inside a Hydra app: reuse its search path
        return hydra_compose(config_name=config_name, overrides=list(overrides))
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base="1.3"):
        return hydra_compose(config_name=config_name, overrides=list(overrides))


def model_config(name: str = "medium", overrides=(), family: str = "physdock") -> DictConfig:
    """configs/<family>/model/<name>.yaml, resolved in the training config of the family. PhysDock: "medium" (the current structure), "released" (the
    structure of the released parameters); Pomelo (family="pomelo"): "r6121", "tiny". Overrides e.g. ["model.encoder.no_blocks_pairformer=8"]."""
    return compose(f"train_{family}", [f"model={name}", *overrides]).model


def to_dict(cfg) -> dict:
    """Plain dict of a (resolved) config."""
    return OmegaConf.to_container(cfg, resolve=True) if isinstance(cfg, DictConfig) else dict(cfg)
