
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field, ValidationError
from omegaconf import OmegaConf
import json
import os

# --- Configuration Schema ---
class SystemConfig(BaseModel):
    root: str = Field(".", description="Root directory")
    num_workers: int = Field(0, ge=0, description="Number of dataloader workers")
    persistent_workers: bool = Field(False, description="Keep workers alive")
    prefetch_factor: int = Field(2, ge=1, description="Prefetch factor")
    priority: str = Field("normal", description="Process priority")

class DataConfig(BaseModel):
    path: str = Field(..., description="Path to data")
    batch_size: int = Field(32, gt=0, description="Batch size")

class TrainingConfig(BaseModel):
    lr: float = Field(0.001, gt=0, description="Learning Rate")
    epochs: int = Field(10, gt=0, description="Number of epochs")

class Config(BaseModel):
    system: SystemConfig = Field(default_factory=SystemConfig)
    data: DataConfig = Field(..., description="Data Config")
    training: TrainingConfig = Field(default_factory=TrainingConfig)

# --- Config Manager ---

def load_config(config_path: str, overrides: List[str] = None) -> Config:
    """
    Load YAML config, apply overrides, resolve variables, and validate.
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")

    # 1. Load YAML via OmegaConf
    conf = OmegaConf.load(config_path)

    # 2. Merge CLI Overrides
    if overrides:
        cli_conf = OmegaConf.from_dotlist(overrides)
        conf = OmegaConf.merge(conf, cli_conf)

    # 3. Resolve Interpolation (e.g. ${system.root})
    # OmegaConf does this lazily on access, but we want to resolve before converting to current Pydantic
    # Converting to container resolves it.
    resolved_dict = OmegaConf.to_container(conf, resolve=True)

    # 4. Validate against Pydantic Model
    try:
        config_obj = Config(**resolved_dict)
        return config_obj
    except ValidationError as e:
        raise e

def export_schema(output_path: str):
    """
    Generate JSON Schema.
    """
    schema = Config.model_json_schema()
    with open(output_path, 'w') as f:
        json.dump(schema, f, indent=2)

def _resolve_interpolation(conf: Dict) -> Dict:
    """
    Recursively replace ${key} with values.
    (Handled by OmegaConf, but keeping function for API compatibility if needed internally)
    """
    # Placeholder if we ever need manual resolution without OmegaConf
    pass
