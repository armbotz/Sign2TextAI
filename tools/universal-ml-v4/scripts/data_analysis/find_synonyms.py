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
import torch.nn.functional as F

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
    parser = argparse.ArgumentParser()
    parser.add_argument("--threshold", type=float, default=0.90, help="Minimum Softmax confidence required to flag a synonym candidate")
    args = parser.parse_args()
    
    # Target the absolute best performing checkpoint structurally
    exp_dir = r"experiments\2026-02-27\asl_signnet_v12_v001"
    config_path_str = r"config\asl_signnet_v12.yaml"
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    auto_discover("src")
    
    exp_path = Path(exp_dir)
    config_path = Path(config_path_str)
    ckpt_path = exp_path / "checkpoints" / "best_val_Accuracy.ckpt"
    
    if not config_path.exists() or not ckpt_path.exists():
        print(f"Missing config or checkpoint. (Checked: {ckpt_path})")
        return
        
    oc = OmegaConf.load(config_path)
    config = Config(**OmegaConf.to_container(oc, resolve=True))
    vocab_map = load_vocab(config)
        
    # 1. Build Model
    input_shape = config.data.input_shape
    if input_shape[0] is None:
         input_shape[0] = 1
         
    model_dict = config.model.model_dump()
    model_dict["layers"][1]["streams"] = model_dict["layers"][1]["streams"][:3]
    model_dict["layers"][3]["in_dim"] = 384
         
    builder = ModelBuilder()
    try:
        model_dict["load_weights_from"] = str(ckpt_path)
        model = builder.build_model(model_dict, tuple(input_shape))
        model = model.to(device)
        model.eval()
    except Exception as e:
        print(f"Failed to build model: {e}")
        return
        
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
        return

    # Track distinct high-confidence collision vectors
    # Structure: dict[True_Label_ID] = dict[Predicted_Label_ID, Conflict_Count]
    high_conf_collisions = defaultdict(lambda: defaultdict(int))
    
    print(f"\nScanning validation set for False Negative Synonyms (Confidence > {args.threshold*100}%)...")
    with torch.no_grad():
        with torch.amp.autocast('cuda', enabled=config.training.use_amp):
            for batch in tqdm(val_loader, desc="Validating"):
                x = batch["keypoints"].to(device)
                y_true = batch["class_id"].to(device)
                
                for block in feature_eng_blocks:
                    x = block(x)
                
                logits = model(x)
                
                # Extract Softmax Probability (Confidence)
                probs = F.softmax(logits, dim=-1)
                confidences, preds = torch.max(probs, dim=-1)
                
                for i in range(len(y_true)):
                    if preds[i] != y_true[i] and confidences[i].item() >= args.threshold:
                        true_idx = y_true[i].item()
                        pred_idx = preds[i].item()
                        high_conf_collisions[true_idx][pred_idx] += 1

    print("\n\n=======================================================")
    print("PROPOSED HUMAN-IN-THE-LOOP SYNONYM MAP")
    print(f"Filters: Network Prediction Confidence over {args.threshold*100}%")
    print("=======================================================\n")
    
    proposed_map = {}
    total_conflicts = 0

    for true_idx, mistaken_dict in high_conf_collisions.items():
        # Find the single most frequently confused target for this specific true label
        top_confused_idx = max(mistaken_dict, key=mistaken_dict.get)
        count = mistaken_dict[top_confused_idx]
        
        # We only suggest it if the model failed on it physically 2 or more times
        # (This filters out random noise or one-off accidental predictions)
        if count >= 2:
            true_name = vocab_map.get(true_idx, str(true_idx)) if vocab_map else str(true_idx)
            pred_name = vocab_map.get(top_confused_idx, str(top_confused_idx)) if vocab_map else str(top_confused_idx)
            
            # Key = Dataset Label (e.g. "HUG"). Value = Base Output (e.g. "LOVE")
            proposed_map[true_name] = pred_name
            total_conflicts += count
            print(f"[CANDIDATE]: {true_name} \u2794 {pred_name} (Occurrences: {count})")
            
    print(f"\nTotal potential misclassifications rescued by this map: {total_conflicts}")
    
    out_path = Path("src/data/synonyms.json")
    if not out_path.exists():
        with open(out_path, "w") as f:
            # Output an empty dictionary so the user has to fill it out physically
            json.dump(proposed_map, f, indent=4)
        print(f"\n[INFO] Wrote initial candidates to {out_path.absolute()}")
        print("[ACTION REQUIRED] Open synonyms.json and delete any candidates that are just Z-Axis sensor failures!")
    else:
        print(f"\n[INFO] {out_path.name} already exists. Skipping overwrite.")

if __name__ == "__main__":
    main()
