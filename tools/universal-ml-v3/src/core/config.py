from typing import Any, Dict, List, Optional, Union
from pydantic import BaseModel, Field, validator
from omegaconf import OmegaConf

class TrainingConfig(BaseModel):
    batch_size: int = Field(32, gt=0)
    lr: float = Field(0.001, gt=0)
    epochs: int = Field(10, gt=0)
    grad_clip_norm: Optional[float] = 1.0
    amp: bool = True
    accumulate_grad_steps: int = 1
    seed: int = 42
    debug: bool = False
    resume: bool = False
    num_workers: int = 4
    prefetch_factor: int = 2

class ProcessorConfig(BaseModel):
    raw_path: str
    keypoints_export_path: str
    mediapipe_workers: int = 4
    rerun_extraction: bool = False
    rerun_conversion: bool = False
    merge_splits: List[str] = Field(default_factory=lambda: ["train"])

class DataConfig(BaseModel):
    arrow_path: str # Path to final ready-to-use Arrow file
    stats_path: Optional[str] = None
    tokenizer_path: Optional[str] = None
    pretrained_tokenizer_model: Optional[str] = "HuggingFaceTB/SmolLM2-135M-Instruct"
    # Sampler configs
    use_weighted_sampler: bool = False

class ModelConfig(BaseModel):
    name: str # Registry name
    input_dim: Union[int, str] = "auto" 
    params: Dict[str, Any] = Field(default_factory=dict)

class TaskConfig(BaseModel):
    name: str
    loss: str
    metrics: List[str] = Field(default_factory=list)

class AppConfig(BaseModel):
    project_name: str = "universal-ml-v3"
    run_name: Optional[str] = None
    output_dir: str = "experiments"
    
    training: TrainingConfig
    data: DataConfig
    processor: ProcessorConfig
    model: ModelConfig
    task: TaskConfig

    @classmethod
    def load(cls, config_path: str, overrides: Optional[List[str]] = None) -> "AppConfig":
        """
        Loads YAML config, applies overrides, and validates with Pydantic.
        """
        # 1. Load YAML
        conf = OmegaConf.load(config_path)
        
        # 2. Merge Overrides (e.g. ["training.lr=0.01"])
        if overrides:
            cli_conf = OmegaConf.from_dotlist(overrides)
            conf = OmegaConf.merge(conf, cli_conf)
            
        # 3. Convert to container and validate
        container = OmegaConf.to_container(conf, resolve=True)
        return cls(**container)
