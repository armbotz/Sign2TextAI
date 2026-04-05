
from typing import List, Dict, Any, Optional, Union
from pydantic import BaseModel, Field, ValidationError, ConfigDict
from omegaconf import OmegaConf
import json
import os

# --- Configuration Schema ---
class SystemConfig(BaseModel):
    model_config = ConfigDict(extra="allow")
    root: str = Field(".", description="Root directory")
    num_workers: int = Field(0, ge=0, description="Number of dataloader workers")
    persistent_workers: bool = Field(False, description="Keep workers alive")
    prefetch_factor: int = Field(2, ge=1, description="Prefetch factor")
    priority: str = Field("normal", description="Process priority")

class DataConfig(BaseModel):
    model_config = ConfigDict(extra="allow")
    train_path: str = Field(..., description="Path to training arrow file")
    val_path: str = Field(..., description="Path to validation arrow file")
    input_shape: Optional[List[Any]] = Field(None, description="Expected input shape [B, T, V, C]")
    tokenizer_name: Optional[str] = Field(None, description="HF tokenizer model name")
    batch_size: int = Field(32, gt=0, description="Batch size")
    memorize_limit: Optional[int] = Field(None, description="If set, only generate this many unique samples and repeat them")

class SchedulerConfig(BaseModel):
    model_config = ConfigDict(extra="allow")
    type: str = Field("cosine", description="Scheduler type")
    warmup_steps: int = Field(0, ge=0, description="Warmup steps")

class MetricConfig(BaseModel):
    model_config = ConfigDict(extra="allow")
    type: str = Field(..., description="Metric type name")
    k: Optional[int] = Field(None, description="K for top-k metrics")

class TrainingConfig(BaseModel):
    model_config = ConfigDict(extra="allow")
    lr: float = Field(0.001, gt=0, description="Learning Rate")
    epochs: int = Field(10, gt=0, description="Number of epochs")
    batch_size: int = Field(32, gt=0, description="Legacy batch size (physical = logical)")
    logical_batch_size: Optional[int] = Field(None, description="Logical batch size for gradient accumulation")
    physical_batch_size: Optional[int] = Field(None, description="Max physical batch size per GPU forward pass")
    freeze_epochs: int = Field(0, ge=0, description="Epochs to freeze body layers during finetuning")
    frozen_lr: Optional[float] = Field(None, description="LR for un-frozen body layers after freeze_epochs")
    use_amp: bool = Field(False, description="Use automatic mixed precision")
    gradient_clip_val: float = Field(0.0, ge=0, description="Max gradient norm for clipping (0=disabled)")
    decoder_input_dropout: float = Field(0.0, ge=0, le=1.0, description="Probability of zeroing out a decoder input token during training")
    loss: Union[str, Dict[str, Any]] = Field("CrossEntropy", description="Loss function name or config dict")
    metrics: List[MetricConfig] = Field(default_factory=list, description="Metric configs")
    scheduler: Optional[SchedulerConfig] = Field(None, description="LR scheduler config")

class ModelConfig(BaseModel):
    model_config = ConfigDict(extra="allow")
    feature_engineering: List[Dict[str, Any]] = Field(default_factory=list, description="GPU Feature Engineering block configs")
    layers: List[Dict[str, Any]] = Field(default_factory=list, description="Model architectural layer configs")

class LoggingConfig(BaseModel):
    model_config = ConfigDict(extra="allow")
    use_tensorboard: bool = Field(False, description="Enable TensorBoard logging")
    log_predictions: int = Field(0, ge=0, description="Number of validation sequences to decode and print per epoch")

class CheckpointConfig(BaseModel):
    model_config = ConfigDict(extra="allow")
    enabled: bool = Field(True, description="Enable model saving")
    monitor_metric: str = Field("val_loss", description="Metric to monitor")
    monitor_mode: str = Field("min", description="min or max")
    save_top_k: int = Field(1, ge=1, description="Number of best checkpoints to keep")

class Config(BaseModel):
    model_config = ConfigDict(extra="allow")
    name: str = Field("default", description="Experiment name")
    run_dir: str = Field("experiments/default", description="Run output directory")
    system: SystemConfig = Field(default_factory=SystemConfig)
    data: DataConfig = Field(..., description="Data Config")
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    checkpointing: CheckpointConfig = Field(default_factory=CheckpointConfig)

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
