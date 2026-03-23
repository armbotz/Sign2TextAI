import os
import argparse
import torch
import torch.nn as nn
from pathlib import Path
from tqdm import tqdm
from collections import defaultdict
import json
import numpy as np

from src.core.config import Config
from omegaconf import OmegaConf
from src.model.builder import ModelBuilder
from src.core.registry import auto_discover, get as get_from_registry

def load_vocab(config: Config):
    try:
        vocab_path = Path(config.data.arrow_output_dir) / "gloss_vocab.json"
        if vocab_path.exists():
            with open(vocab_path, "r") as f:
                vocab = json.load(f)
            return {v: k for k, v in vocab.items()}
    except Exception as e:
        print(f"Vocab load failed: {e}")
    return None

def main():
    experiments = [
        (r"experiments\2026-02-27\asl_signnet_v12_v001", r"config\asl_signnet_v12.yaml"),
        (r"experiments\2026-02-27\asl_signnet_v12_v002", r"config\asl_signnet_v12.yaml"),
        (r"experiments\2026-02-27\asl_signnet_v8_v009", r"config\asl_signnet_v8.yaml")
    ]
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    auto_discover("src")
    
    model_errors = {}
    vocab_map = None

    for exp_dir, config_path_str in experiments:
        print(f"\n--- Analyzing {exp_dir} ---")
        exp_path = Path(exp_dir)
        config_path = Path(config_path_str)
        ckpt_path = exp_path / "checkpoints" / "best_val_Accuracy.ckpt"
        
        if not config_path.exists() or not ckpt_path.exists():
            print(f"Missing config or checkpoint. Skipping. (Checked: {ckpt_path})")
            continue
            
        oc = OmegaConf.load(config_path)
        config = Config(**OmegaConf.to_container(oc, resolve=True))
        
        if vocab_map is None:
            vocab_map = load_vocab(config)
            
        # 1. Build Model
        input_shape = config.data.input_shape
        if input_shape[0] is None:
             input_shape[0] = 1
             
        model_dict = config.model.model_dump()
        
        # Hardware topology backward-compatibility overrides for legacy V8/V12 models
        if "v8_v005" in exp_dir:
            model_dict["layers"][1]["out_dim"] = 256
            model_dict["layers"][2]["in_dim"] = 256
            
        if "v12_v001" in exp_dir:
            model_dict["layers"][1]["streams"] = model_dict["layers"][1]["streams"][:3]
            model_dict["layers"][3]["in_dim"] = 384
             
        builder = ModelBuilder()
        try:
            config.model.load_weights_from = str(ckpt_path)
            # Make sure builder knows about injected weights
            model_dict["load_weights_from"] = str(ckpt_path)
            model = builder.build_model(model_dict, tuple(input_shape))
            model = model.to(device)
            model.eval()
        except Exception as e:
            print(f"Failed to build model: {e}")
            continue
            
        # 2. Build Feature Engineering for GPU
        feature_eng_blocks = nn.ModuleList()
        if hasattr(config.data, "feature_engineering"):
            for fe_conf in config.data.feature_engineering:
                fe_cls = get_from_registry("layers", fe_conf["type"])
                feature_eng_blocks.append(fe_cls(fe_conf).to(device))

        # 3. Build Loader
        try:
            from src.data.adapters.runtime import RuntimeDataAdapter
            from src.data.normalizer import PoseNormalizer
            
            val_source = get_from_registry("blocks", "ArrowSourceBlock")({
                "arrow_path": config.data.val_path,
                "split": "val"
            })
            
            normalize_cfg = getattr(config.data, "normalize", False)
            normalizer = PoseNormalizer(mode=normalize_cfg if isinstance(normalize_cfg, str) else "center_only") if normalize_cfg else None
            
            val_adapter = RuntimeDataAdapter(
                tokenizer=None, normalizer=normalizer,
                task_mode=getattr(config.data, "task_mode", "classification"), augmentations=None
            )
            
            loader_block_cls = get_from_registry("blocks", "RuntimeLoaderBlock")
            val_loader = loader_block_cls(val_source, val_adapter, {
                "batch_size": 32, "num_workers": config.system.num_workers,
                "shuffle": False, "drop_last": False
            }).loader
        except Exception as e:
            print(f"Data mapping failed: {e}")
            continue

        errors = set()
        
        with torch.no_grad():
            with torch.cuda.amp.autocast(enabled=config.training.use_amp):
                for batch in tqdm(val_loader, desc="Validating"):
                    x = batch["keypoints"].to(device)
                    y_true = batch["class_id"].to(device)
                    
                    for block in feature_eng_blocks:
                        x = block(x)
                    
                    logits = model(x)
                    preds = torch.argmax(logits, dim=-1)
                    
                    for i in range(len(y_true)):
                        if preds[i] != y_true[i]:
                            errors.add((y_true[i].item(), preds[i].item()))

        model_errors[exp_dir] = errors
        print(f"Found {len(errors)} unique (True -> Pred) error patterns.")
        
        # Aggressive memory cleanup to prevent OOM clashes with background training process
        del model
        del val_loader
        del feature_eng_blocks
        torch.cuda.empty_cache()

    if len(model_errors) < 2:
        print("Not enough successful model evaluations to perform intersection.")
        return

    common_errors = set.intersection(*model_errors.values())
    
    print(f"\n=======================================================")
    print(f"CROSS-MODEL FAILURE ANALYSIS")
    print(f"=======================================================")
    print(f"Total Shared Unique Error Patterns: {len(common_errors)}")
    
    true_label_fails = defaultdict(list)
    for (t, p) in common_errors:
        true_label_fails[t].append(p)
        
    print(f"Number of distinct ASL signs systematically misclassified: {len(true_label_fails)}")
    print("\nTop 20 most problematic signs (and what they are commonly confused for):")
    
    sorted_fails = sorted(true_label_fails.items(), key=lambda item: len(item[1]), reverse=True)
    
    for t_idx, confusions in sorted_fails[:20]:
        sign_name = vocab_map.get(t_idx, str(t_idx)) if vocab_map else str(t_idx)
        confused_names = [vocab_map.get(p, str(p)) if vocab_map else str(p) for p in confusions][:5]
        print(f"  [Sign: {sign_name}] -> Systematically misclassified as: {confused_names}")
            
if __name__ == "__main__":
    main()
