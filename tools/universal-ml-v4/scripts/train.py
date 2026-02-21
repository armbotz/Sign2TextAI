import argparse
import random
import numpy as np
import torch
import os
import logging
from src.core.config import load_config
from src.core.system import set_high_priority
from src.engine.runners.deep_learning import DeepLearningRunner
from src.core.registry import auto_discover

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("TrainScript")

def _setup_reproducibility(seed: int):
    """
    Set seeds for random, numpy, and torch.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Ensure deterministic behavior if possible
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    logger.info(f"Reproducibility seed set to: {seed}")

def _parse_args():
    parser = argparse.ArgumentParser(description="Universal ML v4 Training Script")
    parser.add_argument("--config", type=str, required=True, help="Path to config YAML")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--resume", action="store_true", help="Resume from last checkpoint")
    
    # Allow for dot-list overrides
    args, overrides = parser.parse_known_args()
    return args, overrides

def main():
    args, overrides = _parse_args()
    
    # 1. Auto-discover components
    auto_discover("src")
    
    # 2. Setup Priority
    set_high_priority()
    
    # 3. Setup Seeds
    _setup_reproducibility(args.seed)
    
    # 4. Load Config
    try:
        # Pydantic validation happens here
        config = load_config(args.config, overrides)
        logger.info(f"Config loaded and validated from {args.config}")
    except Exception as e:
        logger.error(f"Failed to load/validate config: {e}")
        return

    # 5. Instantiate Runner
    try:
        # Convert Pydantic model to dict for the runner if needed, 
        # or update runner to accept the object. 
        # Current runner expects a dict.
        config_dict = config.model_dump()
        runner = DeepLearningRunner(config_dict)
        
        # 6. Run
        # Note: Loader instantiation logic will be refined in Phase 2
        # For now, we assume the runner might handle its own loaders or they are passed.
        # In a fully modular setup, we'd build the loaders here via Registry.
        runner.run(train_loader=None, val_loader=None)
        
    except Exception as e:
        logger.error(f"Execution failed: {e}")
        raise e

if __name__ == "__main__":
    main()
