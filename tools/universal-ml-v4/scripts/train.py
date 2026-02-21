import argparse
import random
import numpy as np
import torch
import os
import logging
from src.core.config import load_config
from src.core.system import set_high_priority
from src.engine.runners.deep_learning import DeepLearningRunner
from src.core.registry import auto_discover, get as get_from_registry
from src.data.processors.asl import ASLProcessor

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
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    logger.info(f"Reproducibility seed set to: {seed}")

def _parse_args():
    parser = argparse.ArgumentParser(description="Universal ML v4 Training Script")
    parser.add_argument("--config", type=str, required=True, help="Path to config YAML")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--resume", action="store_true", help="Resume from last checkpoint")
    
    args, overrides = parser.parse_known_args()
    return args, overrides

def prepare_data_if_missing(config):
    """
    Runs the ASLProcessor if arrow files don't exist.
    """
    train_path = config.data.train_path
    val_path = config.data.val_path
    
    if not os.path.exists(train_path) or not os.path.exists(val_path):
        logger.info("Arrow files missing. Running ASLProcessor...")
        processor_config = {
            "num_workers": config.system.num_workers,
        }
        # Pass raw data paths from config if available
        if hasattr(config.data, "raw_keypoints_dir") and config.data.raw_keypoints_dir:
            processor_config["raw_keypoints_dir"] = config.data.raw_keypoints_dir
        if hasattr(config.data, "csv_splits_dir") and config.data.csv_splits_dir:
            processor_config["csv_splits_dir"] = config.data.csv_splits_dir
        if hasattr(config.data, "arrow_output_dir") and config.data.arrow_output_dir:
            processor_config["output_dir"] = config.data.arrow_output_dir
        if hasattr(config.data, "combine_splits_for_train") and config.data.combine_splits_for_train:
            processor_config["combine_splits_for_train"] = list(config.data.combine_splits_for_train)

        processor = ASLProcessor(processor_config)
        processor.process()
    else:
        logger.info("Training-ready data found. Skipping ETL.")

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
        config = load_config(args.config, overrides)
        logger.info(f"Config loaded and validated from {args.config}")
    except Exception as e:
        logger.error(f"Failed to load/validate config: {e}")
        return

    # 5. Data Prep (Blocker 1 & 2)
    prepare_data_if_missing(config)

    # 6. Instantiate Data Pipeline (Blocker 3)
    # Using Registry to build the loader
    try:
        # Build Train Loader
        train_source = get_from_registry("blocks", "ArrowSourceBlock")({
            "arrow_path": config.data.train_path,
            "split": "train"
        })
        
        # Simple Adapter for now
        adapter_cls = get_from_registry("adapters", "RuntimeDataAdapter") # If we register it
        # Since RuntimeDataAdapter is a class not in registry yet, we import directly or register it
        from src.data.adapters.runtime import RuntimeDataAdapter
        from src.data.tokenizer import TokenizerWrapper
        
        tokenizer = TokenizerWrapper(config.data.tokenizer_name)
        adapter = RuntimeDataAdapter(tokenizer=tokenizer)
        
        loader_block_cls = get_from_registry("blocks", "RuntimeLoaderBlock")
        loader_config = {
            "batch_size": config.training.batch_size,
            "num_workers": config.system.num_workers,
            "persistent_workers": getattr(config.system, "persistent_workers", True),
            "pin_memory": True,
            "prefetch_factor": getattr(config.system, "prefetch_factor", 2),
        }
        train_loader_block = loader_block_cls(
            train_source, adapter,
            {**loader_config, "shuffle": True}
        )
        
        # Build Val Loader
        val_source = get_from_registry("blocks", "ArrowSourceBlock")({
            "arrow_path": config.data.val_path,
            "split": "val"
        })
        val_loader_block = loader_block_cls(
            val_source, adapter,
            {**loader_config, "shuffle": False}
        )
        
    except Exception as e:
        logger.error(f"Failed to build data pipeline: {e}")
        return

    # 7. Instantiate Runner
    try:
        config_dict = config.model_dump()
        runner = DeepLearningRunner(config_dict)
        
        # 8. Run (Blocker 3)
        runner.run(
            train_loader=train_loader_block.loader, 
            val_loader=val_loader_block.loader
        )
        
    except Exception as e:
        logger.error(f"Execution failed: {e}")
        raise e

if __name__ == "__main__":
    main()
