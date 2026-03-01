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
    torch.backends.cudnn.benchmark = False  # Must be False with dynamic batch sizes (BucketSampler)
    logger.info(f"Reproducibility seed set to: {seed}")

def _parse_args():
    parser = argparse.ArgumentParser(description="Universal ML v4 Training Script")
    parser.add_argument("--config", type=str, required=True, help="Path to experiment YAML config")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--device", type=str, default="cuda", help="Target device (cuda/cpu)")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint (.ckpt) to resume from")
    parser.add_argument("--eval_only", action="store_true", help="Run validation only and exit")
    
    args, overrides = parser.parse_known_args()
    return args, overrides

def prepare_data_if_missing(config):
    """
    Runs the ASLProcessor if arrow files don't exist or force_reprocess is set.
    """
    train_path = config.data.train_path
    val_path = config.data.val_path
    force = getattr(config.data, "force_reprocess", False)
    
    if force or not os.path.exists(train_path) or not os.path.exists(val_path):
        reason = "force_reprocess=true" if force else "Arrow files missing"
        logger.info(f"{reason}. Running ASLProcessor...")
        processor_config = {
            "num_workers": config.system.num_workers,
            "force_reprocess": True,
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
    resume_path = args.resume
    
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

    # 4.6. Limit PyTorch VRAM reservation (before any CUDA ops)
    vram_fraction = getattr(config.system, "vram_fraction", None)
    if vram_fraction and torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(float(vram_fraction))
        total_vram_mb = torch.cuda.get_device_properties(0).total_memory / 1024**2
        logger.info(f"VRAM limited to {vram_fraction*100:.0f}% ({total_vram_mb * vram_fraction:.0f}/{total_vram_mb:.0f} MB)")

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
        # Values: false/off, "center_only", "full" (or true = "center_only")
        from src.data.normalizer import PoseNormalizer

        normalize_cfg = getattr(config.data, "normalize", False)
        normalizer = None
        if normalize_cfg:
            mode = normalize_cfg if isinstance(normalize_cfg, str) else "center_only"
            normalizer = PoseNormalizer(mode=mode)
            logger.info(f"PoseNormalizer enabled (mode={mode})")
        else:
            logger.info("PoseNormalizer disabled (set data.normalize to 'center_only' or 'full')")

        # Adapters: Train gets augmentations, Val is clean. Both get normalizer.
        train_adapter = RuntimeDataAdapter(
            tokenizer=tokenizer, 
            normalizer=normalizer,
            task_mode=task_mode,
            augmentations=augmentations,
            use_synonym_map=getattr(config.data, "use_synonym_map", False)
        )
        val_adapter = RuntimeDataAdapter(
            tokenizer=tokenizer, 
            normalizer=normalizer,
            task_mode=task_mode,
            augmentations=None,
            use_synonym_map=getattr(config.data, "use_synonym_map", False)
        )
        
        # Loader config with performance settings
        loader_block_cls = get_from_registry("blocks", "RuntimeLoaderBlock")
        train_conf = getattr(config, "training", None)
        sampler_type = getattr(train_conf, "sampler", "bucket") if train_conf else "bucket"
        max_vram_tokens = getattr(train_conf, "max_vram_tokens", None) if train_conf else None
        # Resolve batch sizes (backward-compatible)
        physical_bs = getattr(train_conf, "physical_batch_size", None) or config.training.batch_size
        logical_bs = getattr(train_conf, "logical_batch_size", None) or config.training.batch_size
        
        loader_config = {
            "batch_size": physical_bs,  # BucketSampler uses physical batch size
            "num_workers": config.system.num_workers,
            "persistent_workers": getattr(train_conf, "persistent_workers", True),
            "pin_memory": getattr(train_conf, "pin_memory", True),
            "prefetch_factor": getattr(train_conf, "prefetch_factor", 2),
            "sampler": sampler_type,
            "max_vram_tokens": max_vram_tokens,
            "drop_last": getattr(train_conf, "drop_last", False),
            "feature_engineering": [], # MOVED TO GPU
        }
        train_loader_block = loader_block_cls(
            train_source, train_adapter,
            {**loader_config, "shuffle": True, "augmentations": []} # MOVED TO GPU
        )
        
        # Build Val Loader (no bucket sampling needed for val — sequential)
        val_source = get_from_registry("blocks", "ArrowSourceBlock")({
            "arrow_path": config.data.val_path,
            "split": "val"
        })
        val_loader_block = loader_block_cls(
            val_source, val_adapter,
            {**loader_config, "shuffle": False, "sampler": "default", "augmentations": []}
        )
        
    except Exception as e:
        logger.error(f"Failed to build data pipeline: {e}")
        return

    # 7. Instantiate pre-processors and Runner
    try:
        # Build feature engineering blocks
        feature_configs = getattr(config.data, "feature_engineering", [])
        feature_eng_blocks = []
        if feature_configs:
            import src.model.layers.blocks
            from src.core.registry import Registry
            for conf in feature_configs:
                block_cls = Registry.get("layers", conf["type"])
                feature_eng_blocks.append(block_cls(conf))
                
        config_dict = config.model_dump()
        runner = DeepLearningRunner(config_dict)
        
        # Pass them to runner to execute on GPU
        runner.setup_preprocessors(augmentations, feature_eng_blocks)
        
        # Resume if requested
        if resume_path:
            runner.load_checkpoint(resume_path)
            
        if getattr(args, "eval_only", False):
            logger.info("Initializing eval-only pass (skipping training)...")
            runner.train_loader = train_loader_block.loader
            runner.val_loader = val_loader_block.loader
            metrics = runner.validate()
            logger.info(f"Evaluation Results: {metrics}")
            return
            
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
