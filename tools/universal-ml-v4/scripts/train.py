import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import argparse
import random
import numpy as np
import torch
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
    parser.add_argument("--max_batches", type=int, default=None, help="Limit number of physical batches per epoch (for debugging)")
    parser.add_argument("--samples_per_epoch", type=int, default=None, help="Override samples_per_epoch (for debugging)")
    parser.add_argument("--epochs", "--training.epochs", type=int, dest="epochs", default=None, help="Override number of training epochs")
    
    args, overrides = parser.parse_known_args()
    return args, overrides

def prepare_data_if_missing(config):
    """
    Runs the ASLProcessor if arrow files don't exist or force_reprocess is set.
    """
    train_path = config.data.train_path
    val_path = config.data.val_path
    force = getattr(config.data, "force_reprocess", False)
    
    # If using generative training, we don't need a static training arrow file to exist.
    is_generative = getattr(config.data, "generative_training", False)
    
    train_missing = not os.path.exists(train_path) if not is_generative else False
    val_missing = not os.path.exists(val_path)

    if force or train_missing or val_missing:
        if force:
            reason = "force_reprocess=true"
        elif train_missing:
            reason = f"Training Arrow file missing: {train_path}"
        else:
            reason = f"Validation Arrow file missing: {val_path}"
            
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
        if hasattr(config.data, "csv_splits") and config.data.csv_splits:
            processor_config["csv_splits"] = config.data.csv_splits
        if hasattr(config.data, "vocab_path") and config.data.vocab_path:
            processor_config["vocab_path"] = config.data.vocab_path
        if hasattr(config.data, "dataset_prefix") and config.data.dataset_prefix:
            processor_config["dataset_prefix"] = config.data.dataset_prefix

        processor = ASLProcessor(processor_config)
        processor.process()
    else:
        logger.info("Training-ready data found. Skipping ETL.")

def run_orchestration_preflight(config):
    """
    Executes automated pre-training orchestration:
    1. Vocab Generation / Loading (dynamically injecting blank_index)
    2. Weight Grafting (dynamically updating config.training.resume)
    """
    orbit = getattr(config, "orchestration", None)
    
    vocab_path = getattr(config.data, "vocab_path", None)
    force_vocab = getattr(orbit, "force_reprocess_vocab", False) if isinstance(orbit, dict) else (getattr(orbit, "force_reprocess_vocab", False) if orbit else False)
    
    # 1. Automated Vocabulary
    vocab_dict = {}
    if vocab_path:
        from pathlib import Path
        vocab_file = Path(vocab_path)
        if force_vocab or not vocab_file.exists():
            logger.info("Executing automated vocabulary generation...")
            import pandas as pd
            import json
            
            base_vocab_path = Path("data/training_ready/asl_citizen_arrow/gloss_vocab.json")
            if base_vocab_path.exists():
                with open(base_vocab_path, "r", encoding="utf-8") as f:
                    vocab_dict = json.load(f)
            else:
                vocab_dict = {}
            
            current_index = max(vocab_dict.values()) + 1 if vocab_dict else 0
            novel_glosses = set()
            
            csv_dir = Path(getattr(config.data, "csv_splits_dir", "data/How2Sign"))
            splits = getattr(config.data, "csv_splits", {})
            for split_name, split_path in splits.items():
                csv_p = csv_dir / f"{split_path}.csv"
                if csv_p.exists():
                    df = pd.read_csv(csv_p)
                    col_gloss = "GLOSS" if "GLOSS" in df.columns else "Gloss"
                    for _, row in df.iterrows():
                        raw = row.get(col_gloss)
                        if pd.isna(raw): continue
                        for w in str(raw).strip().upper().split():
                            w_clean = w.strip()
                            if w_clean and w_clean not in vocab_dict:
                                novel_glosses.add(w_clean)
            
            for word in sorted(list(novel_glosses)):
                vocab_dict[word] = current_index
                current_index += 1
                
            if "<unk>" not in vocab_dict:
                vocab_dict["<unk>"] = current_index
                current_index += 1
            if "<blank>" not in vocab_dict:
                vocab_dict["<blank>"] = current_index
                current_index += 1
            
            vocab_file.parent.mkdir(parents=True, exist_ok=True)
            with open(vocab_file, "w", encoding="utf-8") as f:
                json.dump(vocab_dict, f, indent=4)
            logger.info(f"Generated union vocabulary: {len(vocab_dict)} classes")
        else:
            import json
            with open(vocab_file, "r", encoding="utf-8") as f:
                vocab_dict = json.load(f)
                
        if "<blank>" in vocab_dict and getattr(config, "training", None):
            loss_dict = getattr(config.training, "loss", None)
            if isinstance(loss_dict, dict):
                loss_dict["blank_index"] = vocab_dict["<blank>"]
                logger.info(f"Injected dynamic blank_index: {vocab_dict['<blank>']}")
            
            # Inject blank_index into metrics
            if hasattr(config.training, "metrics"):
                for metric in config.training.metrics:
                    if getattr(metric, "type", "") == "WordErrorRate":
                        metric.model_config["extra"] = "allow" # In case it was strict
                        setattr(metric, "blank_index", vocab_dict["<blank>"])
                        
    # 1.5. Dynamic Architecture Shape Injection
    if getattr(config, "model", None) and hasattr(config.model, "layers") and config.model.layers:
        last_layer = config.model.layers[-1]
        
        task_mode = getattr(config.data, "task_mode", "classification") if getattr(config, "data", None) else "classification"
        is_seq2seq = task_mode == "seq2seq"
        
        # Seq2Seq out_dim injection
        if is_seq2seq and last_layer.get("type", "") == "LinearBlock" and "out_dim" in last_layer:
            vocab_size = max(vocab_dict.values()) + 1 if vocab_dict else 0
            last_layer["out_dim"] = vocab_size
            logger.info(f"Injected dynamic sequence out_dim: {vocab_size} classes")

        # Inject dynamic in_dim based on feature engineering slicing
        feature_configs = getattr(config.data, "feature_engineering", []) if getattr(config, "data", None) else []
        arrow_dir = getattr(config.data, "arrow_output_dir", "data/training_ready/asl_citizen_arrow") if getattr(config, "data", None) else "data/training_ready/asl_citizen_arrow"
        
        try:
            from pathlib import Path
            import json
            meta_path = Path(arrow_dir) / "features_metadata.json"
            if meta_path.exists():
                with open(meta_path, 'r', encoding='utf-8') as f:
                    meta = json.load(f)
                layout = meta.get("channel_layout", {})
                indices = []
                if "base" in layout:
                    start, end = layout["base"]
                    indices.extend(list(range(start, end)))
                    
                dynamic_added_channels = 0
                for blk in feature_configs:
                    btype = blk.get("type", "")
                    if btype in layout:
                        start, end = layout[btype]
                        indices.extend(list(range(start, end)))
                    elif blk.get("is_dynamic", False) or btype in ["HandAnglesBlock", "PinchDistancesBlock", "EnergyFeatureBlock"]:
                        dynamic_added_channels += blk.get("added_channels", 0)
                        
                in_dim = len(set(indices)) + dynamic_added_channels
                logger.info(f"Dynamic Feature Slicing: Active Input Dimension = {in_dim}")
                
                if getattr(config.data, "input_shape", None) and isinstance(config.data.input_shape, list):
                    config.data.input_shape[-1] = in_dim
                    
                def inject_in_dim(layers, expected_old_dim):
                    for layer in layers:
                        # layer is a dictionary as per Pydantic ModelConfig Schema List[Dict[str, Any]]
                        layer_type = layer.get("type", "")
                        if layer_type in ["FeatureNormalizationBlock", "LinearBlock"]:
                            current_in_dim = layer.get("in_dim", None)
                            if current_in_dim == expected_old_dim:
                                layer["in_dim"] = in_dim
                        elif layer_type == "ParallelStreamsBlock":
                            layer["in_dim"] = in_dim
                            streams = layer.get("streams", [])
                            for stream in streams:
                                stream_layers = stream.get("layers", [])
                                inject_in_dim(stream_layers, expected_old_dim)

                inject_in_dim(config.model.layers, meta.get("total_channels", 28))
        except Exception as e:
            logger.warning(f"Failed to calculate dynamic in_dim: {e}")

    # 2. Automated Weight Grafting
    graft_source = getattr(orbit, "graft_source", None) if orbit and not isinstance(orbit, dict) else (orbit.get("graft_source") if orbit else None)
    graft_target = getattr(orbit, "graft_target", None) if orbit and not isinstance(orbit, dict) else (orbit.get("graft_target") if orbit else None)
    
    if graft_source and graft_target:
        from pathlib import Path
        source_p = Path(graft_source)
        target_p = Path(graft_target)
        
        if source_p.exists() and not target_p.exists():
            logger.info(f"Executing automated weight grafting from {graft_source}...")
            import torch
            import torch.nn as nn
            
            checkpoint = torch.load(source_p, map_location="cpu", weights_only=True)
            state_dict = checkpoint["state_dict"]
            
            old_vocab_size = 2731
            new_vocab_size = max(vocab_dict.values()) + 1 if vocab_dict else 0
            in_features = 256
            
            task_mode = getattr(config.data, "task_mode", "classification")
            is_seq2seq = task_mode == "seq2seq"
            
            modified_keys = []
            for key, tensor in list(state_dict.items()):
                # Drop TemporalAttentionPool (Layer 10) in seq2seq pre-training
                if is_seq2seq and key.startswith("10."):
                    del state_dict[key]
                    continue
                    
                if tensor.shape == (old_vocab_size, in_features):
                    new_weight = nn.Linear(in_features, new_vocab_size).weight.data.clone()
                    new_weight[:old_vocab_size, :] = tensor.clone()
                    new_key = key.replace("11.", "10.") if is_seq2seq and key.startswith("11.") else key
                    state_dict[new_key] = new_weight
                    if new_key != key:
                        del state_dict[key]
                    modified_keys.append(new_key)
                elif len(tensor.shape) == 1 and tensor.shape[0] == old_vocab_size:
                    new_bias = nn.Linear(in_features, new_vocab_size).bias.data.clone()
                    new_bias[:old_vocab_size] = tensor.clone()
                    new_key = key.replace("11.", "10.") if is_seq2seq and key.startswith("11.") else key
                    state_dict[new_key] = new_bias
                    if new_key != key:
                        del state_dict[key]
                    modified_keys.append(new_key)
                    
            if modified_keys:
                checkpoint["state_dict"] = state_dict
                # Clear all variations of optimizer states to prevent momentum size mismatches
                for opt_key in ["optimizer_states", "optimizer_state_dict", "lr_schedulers", "lr_scheduler_state_dict"]:
                    if opt_key in checkpoint:
                        del checkpoint[opt_key]
                target_p.parent.mkdir(parents=True, exist_ok=True)
                torch.save(checkpoint, target_p)
                logger.info(f"Grafted {len(modified_keys)} tensors. Saved to {target_p}")
            else:
                logger.warning("Grafting failed: Could not find target tensors of size 2731.")
                
        if target_p.exists():
            if not hasattr(config, "training"):
                config.training = {}
            config.training.resume = str(target_p)
            logger.info(f"Overwrote config.training.resume with {graft_target}")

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
        if args.epochs is not None:
            config.training.epochs = args.epochs
            logger.info(f"Overriding training.epochs: {args.epochs}")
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

    # 4.7. Pre-flight Orchestration (Dynamic Vocabs & Grafting)
    run_orchestration_preflight(config)

    # 5. Data Prep (Blocker 1 & 2)
    prepare_data_if_missing(config)

    # 6. Instantiate Data Pipeline (Blocker 3)
    # Using Registry to build the loader
    is_eval_only = getattr(args, "eval_only", False)
    try:
        train_loader_block = None
        train_adapter = None
        if not is_eval_only:
            # Build Train Source
            is_generative = getattr(config.data, "generative_training", False)
            if is_generative:
                source_cls = get_from_registry("blocks", "SyntheticGenerativeSourceBlock")
                # Pass the full data configuration to prevent silent field dropping (e.g. phase_mix)
                data_config = config.data.model_dump() if hasattr(config.data, "model_dump") else dict(config.data)
                
                # CLI Overrides
                if args.samples_per_epoch:
                    data_config["samples_per_epoch"] = args.samples_per_epoch
                    logger.info(f"Overriding samples_per_epoch: {args.samples_per_epoch}")

                # Ensure arrow_path is mapped for backward compatibility in the block
                if "base_arrow_path" in data_config:
                    data_config["arrow_path"] = data_config["base_arrow_path"]
                elif "train_path" in data_config:
                    data_config["arrow_path"] = data_config["train_path"]

                train_source = source_cls(data_config)
                logger.info(f"Loaded SyntheticGenerativeSourceBlock (Infinite Curriculum Mode)")
            else:
                train_source = get_from_registry("blocks", "ArrowSourceBlock")({
                    "arrow_path": config.data.train_path,
                    "split": "train" if not config.data.train_path else None
                })
        
        # Detect task mode: classification (word-level) or seq2seq (sentence-level)
        task_mode = getattr(config.data, "task_mode", "classification")
        
        # Only instantiate tokenizer for seq2seq mode if explicitly provided (HF format)
        from src.data.adapters.runtime import RuntimeDataAdapter
        if task_mode == "seq2seq" and getattr(config.data, "tokenizer_name", None):
            from src.data.tokenizer import get_tokenizer
            tokenizer = get_tokenizer(config.data.tokenizer_name)
            
            # Sync Special Tokens from HF Tokenizer
            config.data.pad_token_id = tokenizer.pad_token_id
            config.data.bos_token_id = tokenizer.bos_token_id
            config.data.eos_token_id = tokenizer.eos_token_id
            
            # [v022] Sync Vocab Size (resized) to Model Layers
            new_vocab_size = tokenizer.vocab_size
            if hasattr(config.model, "layers"):
                for layer in config.model.layers:
                    if "vocab_size" in layer:
                        layer["vocab_size"] = new_vocab_size
                        logger.info(f"Sync: Updated {layer['type']} vocab_size to {new_vocab_size}")

            # [v040] UNIVERSAL Metric Sync: Ensure ALL metrics know the actual special token IDs
            if hasattr(config.training, "metrics"):
                for m_conf in config.training.metrics:
                    m_type = getattr(m_conf, "type", None)
                    if m_type in ["TokenAccuracy", "ExactMatch", "BLEU", "chrF", "SequenceDiagnostics"]:
                        m_conf.pad_index = tokenizer.pad_token_id
                        m_conf.bos_index = tokenizer.bos_token_id
                        m_conf.eos_index = tokenizer.eos_token_id
                        logger.info(f"Sync: Updated {m_type} indices (PAD={tokenizer.pad_token_id}, EOS={tokenizer.eos_token_id})")

            # Remove legacy blank_index semantics for seq2seq to avoid confusion
            if hasattr(config.data, "blank_index"):
                delattr(config.data, "blank_index")
                
            logger.info(f"Seq2Seq Token Sync: PAD={config.data.pad_token_id}, BOS={config.data.bos_token_id}, EOS={config.data.eos_token_id}, VOCAB={new_vocab_size}")
            if config.data.pad_token_id == config.data.eos_token_id or config.data.pad_token_id == config.data.bos_token_id:
                 logger.warning("Triple Collision Detected! Pad token ID is not unique. You should check the tokenizer configuration.")
        else:
            tokenizer = None
            logger.info(f"Task mode: {task_mode} — skipping HF tokenizer (native sequence mappings will be used)")
        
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
            use_synonym_map=getattr(config.data, "use_synonym_map", False),
            config=config.data.model_dump() if hasattr(config.data, "model_dump") else dict(config.data)
        )
        val_adapter = RuntimeDataAdapter(
            tokenizer=tokenizer, 
            normalizer=normalizer,
            task_mode=task_mode,
            augmentations=None,
            use_synonym_map=getattr(config.data, "use_synonym_map", False),
            config=config.data.model_dump() if hasattr(config.data, "model_dump") else dict(config.data)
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
            "pad_token_id": config.data.pad_token_id if hasattr(config.data, "pad_token_id") else None,
        }
        
        if not is_eval_only:
            train_loader_block = loader_block_cls(
                train_source, train_adapter,
                {**loader_config, "shuffle": True, "augmentations": []} # MOVED TO GPU
            )
        
        # Build Val Loader (use same sampler type to prevent OOM on large lengths)
        if getattr(config.data, "memorize_limit", None):
            # [v038] Optimize Validation: Only validate on the unique samples ONCE
            # Greedy decoding is slow; we don't need to repeat it 20x.
            val_config = data_config.copy()
            val_config["samples_per_epoch"] = config.data.memorize_limit
            val_source = source_cls(val_config)
            logger.info(f"Overfitting Mode: Validation capped at {config.data.memorize_limit} unique samples (Speed Optimization)")
        else:
            val_source = get_from_registry("blocks", "ArrowSourceBlock")({
                "arrow_path": config.data.val_path,
                "split": "val" if not config.data.val_path else None
            })
        val_loader_block = loader_block_cls(
            val_source, val_adapter,
            {**loader_config, "shuffle": False, "sampler": sampler_type, "augmentations": []}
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
        
        # Ensure special tokens are reflected in the final runner config
        if tokenizer:
            if "data" not in config_dict: config_dict["data"] = {}
            # Force the IDs from the actual tokenizer object into the runner's dictionary
            config_dict["data"]["pad_token_id"] = tokenizer.pad_token_id
            config_dict["data"]["bos_token_id"] = tokenizer.bos_token_id
            config_dict["data"]["eos_token_id"] = tokenizer.eos_token_id
            logger.info(f"Runner Config Sync: PAD={config_dict['data']['pad_token_id']}, BOS={config_dict['data']['bos_token_id']}, EOS={config_dict['data']['eos_token_id']}")
            
        runner = DeepLearningRunner(config_dict)
        if tokenizer:
            runner.tokenizer = tokenizer
        
        # Pass them to runner to execute on GPU
        runner.setup_preprocessors(augmentations, feature_eng_blocks)
        
        # Resume if requested (CLI argument overrides YAML config)
        resume_path = args.resume or config_dict.get("training", {}).get("resume")
        if resume_path:
            runner.load_checkpoint(resume_path)
            
        if is_eval_only:
            logger.info("Initializing eval-only pass (skipping training)...")
            runner.train_loader = train_loader_block.loader if train_loader_block else None
            runner.val_loader = val_loader_block.loader
            runner.tokenizer = tokenizer
            metrics = runner.validate()
            logger.info(f"Evaluation Results: {metrics}")
            return
            
        # 8. Run (Blocker 3)
        runner.run(
            train_loader=train_loader_block.loader, 
            val_loader=val_loader_block.loader,
            max_batches=args.max_batches,
            tokenizer=tokenizer
        )
        
    except Exception as e:
        logger.error(f"Execution failed: {e}")
        raise e

if __name__ == "__main__":
    main()
