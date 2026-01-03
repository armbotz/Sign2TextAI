import os
from typing import Dict, Any, List, Optional, Type
from omegaconf import OmegaConf, DictConfig
from pydantic import BaseModel, ValidationError

class ConfigParser:
    """
    Handles configuration loading, merging, and validation.
    """
    
    @staticmethod
    def load(config_path: str, overrides: Optional[List[str]] = None) -> DictConfig:
        """
        Loads a YAML config and applies CLI overrides.
        """
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Config file not found: {config_path}")
            
        # 1. Load Base Config
        base_conf = OmegaConf.load(config_path)
        
        # 2. Apply Overrides (list of "key=value" strings)
        if overrides:
            override_conf = OmegaConf.from_dotlist(overrides)
            base_conf = OmegaConf.merge(base_conf, override_conf)
            
        # 3. Resolve interpolations (e.g. ${data.root_dir})
        OmegaConf.resolve(base_conf)
        
        return base_conf

    @staticmethod
    def validate(config: DictConfig, schema: Type[BaseModel]) -> BaseModel:
        """
        Validates the OmegaConf object against a Pydantic schema.
        """
        # Convert to primitive dict
        container = OmegaConf.to_container(config, resolve=True)
        try:
            return schema(**container)
        except ValidationError as e:
            raise ValueError(f"Configuration Validation Failed:\n{e}")
