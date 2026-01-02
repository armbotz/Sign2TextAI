from omegaconf import OmegaConf, DictConfig, ListConfig
from typing import List, Type, Optional, Union
from pydantic import BaseModel, ValidationError
import os
import sys

class ConfigParser:
    """
    Handles hierarchical configuration loading, merging, and validation.
    Wraps OmegaConf.
    """
    
    @staticmethod
    def merge(*config_paths: str, cli_args: Optional[List[str]] = None) -> DictConfig:
        """
        Merge multiple YAML files and optional CLI overrides.
        Order: *config_paths (left to right), then cli_args.
        """
        configs = []
        for path in config_paths:
            if path and os.path.exists(path):
                configs.append(OmegaConf.load(path))
            elif path: # Path was provided but doesn't exist
                raise FileNotFoundError(f"Config file not found: {path}")

        # Base merge
        if not configs:
            merged = OmegaConf.create()
        else:
            merged = OmegaConf.merge(*configs)
            
        # CLI Overrides
        if cli_args:
            cli_conf = OmegaConf.from_dotlist(cli_args)
            merged = OmegaConf.merge(merged, cli_conf)
            
        return merged

    @staticmethod
    def validate(config: Union[DictConfig, ListConfig], schema: Type[BaseModel]) -> BaseModel:
        """
        Validate an OmegaConf object against a Pydantic model.
        Returns the Pydantic model instance.
        """
        # Convert OmegaConf to primitive dict/list
        primitive_conf = OmegaConf.to_container(config, resolve=True)
        
        try:
            return schema(**primitive_conf)
        except ValidationError as e:
            print("Configuration Validation Failed!")
            raise e
