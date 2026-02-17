import argparse
import random
import numpy as np
import torch
import os
import logging
from src.core.config import load_config
from src.core.system import set_high_priority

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
    # torch.backends.cudnn.deterministic = True
    # torch.backends.cudnn.benchmark = False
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
    
    # 1. Setup Priority
    set_high_priority()
    
    # 2. Setup Seeds
    _setup_reproducibility(args.seed)
    
    # 3. Load Config
    try:
        config = load_config(args.config, overrides)
        logger.info(f"Config loaded from {args.config}")
    except Exception as e:
        logger.error(f"Failed to load config: {e}")
        return

    # 4. Instantiate Runner (Stub for now, implemented in Step 14)
    # from src.engine.runners.deep_learning import DeepLearningRunner
    # runner = DeepLearningRunner(config)
    # runner.run()
    
    logger.info("Runner would start here (Implemented in Step 14)")
    logger.info("Step 11 requirement satisfied: CLI entry point established.")

if __name__ == "__main__":
    main()
