import argparse
import torch
import os
import sys
from omegaconf import OmegaConf

# Add tools root to sys.path if not installed as package
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
TOOLS_ROOT = os.path.join(CURRENT_DIR, "..")
sys.path.append(TOOLS_ROOT)

from src.core.config_parser import ConfigParser, resolve_config
from src.core.system import set_seed
from src.data.loader import HybridBucketSampler, PadCollate
from src.modeling.builder import build_model
from src.engine.runners.deep_learning import DeepLearningRunner
from src.engine.task_adapter import TaskAdapter
from src.engine.checkpointer import Checkpointer
from src.engine.callbacks import OOMGuard, CheckpointCallback

# Placeholder Imports for things not fully connected or needing simple generic setup
# In a real app, we'd have a DataBuilder too.
from src.data.io import ParquetDataset 

def main():
    parser = argparse.ArgumentParser(description="Universal ML v2 Trainer")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    parser.add_argument("--overrides", nargs="*", help="OmegaConf overrides")
    args = parser.parse_args()

    # 1. Config
    config = OmegaConf.load(args.config)
    if args.overrides:
        config = OmegaConf.merge(config, OmegaConf.from_dotlist(args.overrides))
    
    # Resolve 'auto' and other macros
    # Resolve Config usually happens AFTER data loading if we need data stats.
    # But for input_dim="auto" we resolve it during Model Build via Dry Run.
    
    # 2. System
    set_seed(config.get("seed", 42))
    
    # 3. Data (Simplified Integration)
    # Ideally use a Registry or Builder for Datasets.
    # Here we assume config.data has necessary paths.
    
    # Note: This checks existence of dataset. 
    # For MVP verification, we assume files exist or user provides valid paths.
    
    # 4. Model
    # Dry Run within build_model handles "auto"
    # We need a dummy input. 
    # Let's create one (1, Input_Dim) if known or (1, 1) to fail fast?
    # In `src/modeling/builder.py`, we implemented Dry Run.
    
    dummy_input = {"x": torch.randn(1, 128)} # Assumption! 
    # In real pipeline, we fetch 1 sample from dataset to be the dummy input.
    
    model = build_model(config, dummy_input)
    
    # 5. Engine Setup
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.get("lr", 1e-3))
    checkpointer = Checkpointer(model, optimizer, save_dir="experiments/runs/test")
    
    task_adapter = TaskAdapter() # Default
    
    runner = DeepLearningRunner(
        model=model,
        optimizer=optimizer,
        checkpointer=checkpointer,
        task_adapter=task_adapter
    )
    
    # 6. Train (Loop mocked for CLI entry sufficiency check)
    print("Training Setup Complete. Starting Runner...")
    # runner.fit(...) 

if __name__ == "__main__":
    main()
