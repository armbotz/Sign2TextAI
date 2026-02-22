import argparse
import random
import numpy as np
import torch
import os
import glob
import logging
from datetime import datetime
from src.core.config import load_config
from src.core.system import set_high_priority
from src.engine.runners.deep_learning import DeepLearningRunner
from src.core.registry import auto_discover, get as get_from_registry
from src.data.processors.asl import ASLProcessor

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("TrainScript")

def _resolve_run_dir(config) -> str:
    """
    Generate a unique experiment directory: experiments/YYYY-MM-DD/name_vNNN
    
    Auto-increments the version number by scanning existing folders.
    Each run gets its own TensorBoard logs to prevent overlap.
    """
    base_dir = getattr(config, "run_dir", "experiments/default")
    # Extract experiment name from the base_dir or config name
    exp_name = getattr(config, "name", os.path.basename(base_dir))
    
    # Date folder
    date_str = datetime.now().strftime("%Y-%m-%d")
    date_dir = os.path.join("experiments", date_str)
    os.makedirs(date_dir, exist_ok=True)
    
    # Find next iteration: scan for existing name_vNNN folders
    existing = glob.glob(os.path.join(date_dir, f"{exp_name}_v*"))
    if existing:
        # Extract version numbers
        versions = []
        for path in existing:
            folder_name = os.path.basename(path)
            try:
                v_str = folder_name.split("_v")[-1]
                versions.append(int(v_str))
            except (ValueError, IndexError):
                continue
        next_version = max(versions) + 1 if versions else 1
    else:
        next_version = 1
    
    run_dir = os.path.join(date_dir, f"{exp_name}_v{next_version:03d}")
    os.makedirs(run_dir, exist_ok=True)
    
    logger.info(f"=" * 60)
    logger.info(f"  Experiment: {exp_name}")
    logger.info(f"  Run:        v{next_version:03d}")
    logger.info(f"  Directory:  {run_dir}")
    logger.info(f"=" * 60)
    
    return run_dir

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

    # 4.5. Resolve unique experiment directory
    run_dir = _resolve_run_dir(config)
    config.run_dir = run_dir

    # 5. Data Prep (Blocker 1 & 2)
    prepare_data_if_missing(config)

    # 6. Instantiate Data Pipeline (Blocker 3)
    # Using Registry to build the loader
    try:
        # Build Train Source
        train_source = get_from_registry("blocks", "ArrowSourceBlock")({
            "arrow_path": config.data.train_path,
            "split": "train"
        })
        
        # Detect task mode: classification (word-level) or seq2seq (sentence-level)
        task_mode = getattr(config.data, "task_mode", "classification")
        
        # Only instantiate tokenizer for seq2seq mode
        from src.data.adapters.runtime import RuntimeDataAdapter
        if task_mode == "seq2seq":
            from src.data.tokenizer import TokenizerWrapper
            tokenizer = TokenizerWrapper(config.data.tokenizer_name)
        else:
            tokenizer = None
            logger.info(f"Task mode: {task_mode} — skipping tokenizer")
        
        # Load Augmentations from config
        augmentations = []
        if hasattr(config.data, "augmentations"):
            for aug_conf in config.data.augmentations:
                aug_type = aug_conf["type"]
                aug_cls = get_from_registry("augmentation", aug_type)
                augmentations.append(aug_cls(aug_conf))
            logger.info(f"Loaded {len(augmentations)} augmentations for training")

        # Pose Normalization (config toggle: data.normalize)
        from src.data.normalizer import PoseNormalizer

        use_normalize = getattr(config.data, "normalize", False)
        normalizer = PoseNormalizer() if use_normalize else None
        if normalizer:
            logger.info("PoseNormalizer enabled: shoulder centering + per-sample standardization")
        else:
            logger.info("PoseNormalizer disabled (set data.normalize: true to enable)")

        # Adapters: Train gets augmentations, Val is clean. Both get normalizer.
        train_adapter = RuntimeDataAdapter(
            tokenizer=tokenizer, 
            normalizer=normalizer,
            task_mode=task_mode,
            augmentations=augmentations
        )
        val_adapter = RuntimeDataAdapter(
            tokenizer=tokenizer, 
            normalizer=normalizer,
            task_mode=task_mode,
            augmentations=None
        )
        
        # Loader config with performance settings
        loader_block_cls = get_from_registry("blocks", "RuntimeLoaderBlock")
        train_conf = getattr(config, "training", None)
        sampler_type = getattr(train_conf, "sampler", "bucket") if train_conf else "bucket"
        max_vram_tokens = getattr(train_conf, "max_vram_tokens", None) if train_conf else None
        
        loader_config = {
            "batch_size": config.training.batch_size,
            "num_workers": config.system.num_workers,
            "persistent_workers": getattr(config.system, "persistent_workers", True),
            "pin_memory": True,
            "prefetch_factor": getattr(config.system, "prefetch_factor", 2),
            "sampler": sampler_type,
            "max_vram_tokens": max_vram_tokens,
            "drop_last": getattr(train_conf, "drop_last", False),
        }
        train_loader_block = loader_block_cls(
            train_source, train_adapter,
            {**loader_config, "shuffle": True}
        )
        
        # Build Val Loader (no bucket sampling needed for val — sequential)
        val_source = get_from_registry("blocks", "ArrowSourceBlock")({
            "arrow_path": config.data.val_path,
            "split": "val"
        })
        val_loader_block = loader_block_cls(
            val_source, val_adapter,
            {**loader_config, "shuffle": False, "sampler": "default"}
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
