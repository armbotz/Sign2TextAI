from omegaconf import OmegaConf, DictConfig
from pathlib import Path
import sys

def load_config(config_path: str, overrides: list[str] = None) -> DictConfig:
    """
    Loads a YAML configuration file and applies CLI overrides.
    Uses OmegaConf for powerful interpolation and merging.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
        
    # Load base config
    conf = OmegaConf.load(path)
    
    # Apply overrides (e.g., ["training.epochs=10", "model.hidden_dim=256"])
    if overrides:
        override_conf = OmegaConf.from_dotlist(overrides)
        conf = OmegaConf.merge(conf, override_conf)
        
    return conf

def save_config(config: DictConfig, save_path: str):
    """
    Saves the configuration to a YAML file.
    """
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(config, save_path)
