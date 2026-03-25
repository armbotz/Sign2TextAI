"""
Model Error Analysis Script
===========================

This script identifies which ASL signs (glosses) are consistently misclassified by the model
and compares these errors across different checkpoints.

How to use:
-----------
1. Run the script pointing to a config file and one or more checkpoints:
   python scripts/analyze_model_errors.py --config config/asl_signnet_v16a_ctr_conformer_best.yaml --checkpoints experiments/2026-03-08/asl_signnet_v16a_ctr_v001/checkpoints/best_val_Accuracy.ckpt experiments/2026-03-07/asl_signnet_v16a_ctr_v007/checkpoints/best_val_Accuracy.ckpt

2. The script will generate:
   - console: A summary of the 20 "Hardest Signs" and most common confusions.
   - diagnostic_report.csv: Full raw stats per gloss for all models.
   - comparison_summary.md: A side-by-side comparison of accuracy across checkpoints.

Example Patterns:
-----------------
To find patterns of hard words, look at the "Consensus Errors" in the console output. 
If all models fail on the same sign, it might be due to:
- High visual similarity (e.g., 'Cousin' vs 'Nephew')
- Noisy/incorrect labels in the dataset.
- Extremely rare signs with few training samples.

"""

import os
import sys
import argparse
import json
import logging
import pandas as pd
import numpy as np
import torch
from tqdm import tqdm
from pathlib import Path
from typing import List, Dict, Any, Tuple

# Add parent dir to path for imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.core.config import load_config
from src.core.registry import auto_discover, get as get_from_registry
from src.engine.runners.deep_learning import DeepLearningRunner

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("ErrorAnalysis")

def parse_args():
    parser = argparse.ArgumentParser(description="Analyze Model Errors and Compare Checkpoints")
    parser.add_argument("--config", type=str, required=True, help="Path to experiment YAML config")
    parser.add_argument("--checkpoints", type=str, nargs='+', required=True, help="List of checkpoint paths to compare")
    parser.add_argument("--top_k", type=int, default=5, help="Number of top confusions to track")
    parser.add_argument("--output_dir", type=str, default="diagnostic_results", help="Directory to save reports")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Device to run on")
    return parser.parse_args()

def load_vocab(vocab_path: str, arrow_dir: str) -> Dict[int, str]:
    if not vocab_path or vocab_path == ".":
        vocab_path = os.path.join(arrow_dir, "gloss_vocab.json")
        
    if not os.path.exists(vocab_path):
        logger.warning(f"Vocab file not found at {vocab_path}. Using integer IDs.")
        return {}
    with open(vocab_path, "r", encoding="utf-8") as f:
        vocab = json.load(f)
    # Reverse mapping: id -> gloss
    return {v: k for k, v in vocab.items()}

def inject_dynamic_dims(config):
    """
    Replicates logic from train.py to ensure model architecture matches 
    the sliced features in the Arrow files.
    """
    feature_configs = getattr(config.data, "feature_engineering", [])
    arrow_dir = getattr(config.data, "arrow_output_dir", "data/training_ready/asl_citizen_arrow")
    
    try:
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
            
            if hasattr(config.data, "input_shape") and config.data.input_shape:
                config.data.input_shape[-1] = in_dim
                
            def inject_in_dim(layers, expected_old_dim):
                for layer in layers:
                    layer_type = layer.get("type", "")
                    if layer_type in ["FeatureNormalizationBlock", "LinearBlock"]:
                        if layer.get("in_dim") == expected_old_dim:
                            layer["in_dim"] = in_dim
                    elif layer_type == "ParallelStreamsBlock":
                        layer["in_dim"] = in_dim
                        for stream in layer.get("streams", []):
                            inject_in_dim(stream.get("layers", []), expected_old_dim)

            inject_in_dim(config.model.layers, meta.get("total_channels", 28))
    except Exception as e:
        logger.warning(f"Failed to calculate dynamic in_dim: {e}")

def run_evaluation(runner: DeepLearningRunner, loader: torch.utils.data.DataLoader) -> List[Dict[str, Any]]:
    runner.model.eval()
    results = []
    
    pbar = tqdm(loader, desc="Running Inference")
    for batch in pbar:
        kp = batch["keypoints"].to(runner.device, non_blocking=True)
        targets = batch["class_id"].to(runner.device, non_blocking=True)
        
        # Apply feature engineering if present
        if runner.feature_engineering_blocks:
            for block in runner.feature_engineering_blocks:
                kp = block(kp)
        
        logits = runner.model(kp)
        
        # Classification mode handling
        if logits.dim() == 4:
            logits = torch.mean(logits, dim=[1, 2])
        elif logits.dim() == 3:
            logits = torch.mean(logits, dim=1)
            
        probs = torch.softmax(logits, dim=-1)
        confidences, preds = torch.max(probs, dim=-1)
        
        for i in range(targets.size(0)):
            results.append({
                "target": targets[i].item(),
                "predict": preds[i].item(),
                "confidence": confidences[i].item(),
                "correct": (preds[i] == targets[i]).item()
            })
            
    return results

def analyze_results(results: List[Dict[str, Any]], id_to_gloss: Dict[int, str], top_k: int = 3):
    df = pd.DataFrame(results)
    
    # Per-gloss stats
    gloss_stats = []
    unique_targets = df['target'].unique()
    
    for target_id in unique_targets:
        target_df = df[df['target'] == target_id]
        total = len(target_df)
        correct = target_df['correct'].sum()
        acc = correct / total if total > 0 else 0
        
        # Find top confusions
        incorrect_df = target_df[target_df['correct'] == False]
        confusions = []
        if not incorrect_df.empty:
            confusion_counts = incorrect_df['predict'].value_counts().head(top_k)
            for pred_id, count in confusion_counts.items():
                gloss = id_to_gloss.get(pred_id, f"ID_{pred_id}")
                confusions.append(f"{gloss} ({count})")
        
        gloss_stats.append({
            "Gloss": id_to_gloss.get(target_id, f"ID_{target_id}"),
            "TargetID": target_id,
            "Samples": total,
            "Accuracy": acc,
            "Errors": total - correct,
            "TopConfusions": ", ".join(confusions),
            "AvgConfidence": target_df['confidence'].mean()
        })
        
    return pd.DataFrame(gloss_stats)

def main():
    args = parse_args()
    auto_discover("src")
    
    # 1. Setup output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 2. Load Config
    config = load_config(args.config)
    
    # 2.5 Injected Dynamic Dims
    inject_dynamic_dims(config)
    
    # 3. Setup Data Loader (Val split)
    from src.data.adapters.runtime import RuntimeDataAdapter
    from src.data.normalizer import PoseNormalizer
    
    normalize_cfg = getattr(config.data, "normalize", False)
    mode = normalize_cfg if isinstance(normalize_cfg, str) else "center_only"
    normalizer = PoseNormalizer(mode=mode) if normalize_cfg else None
    
    val_adapter = RuntimeDataAdapter(
        tokenizer=None, 
        normalizer=normalizer,
        task_mode="classification",
        augmentations=None,
        config=config.data.model_dump() if hasattr(config.data, "model_dump") else dict(config.data)
    )
    
    val_source = get_from_registry("blocks", "ArrowSourceBlock")({
        "arrow_path": config.data.val_path,
        "split": "val"
    })
    
    loader_block_cls = get_from_registry("blocks", "RuntimeLoaderBlock")
    loader_config = {
        "batch_size": config.data.batch_size,
        "num_workers": config.system.num_workers,
        "shuffle": False,
        "sampler": "bucket"
    }
    val_loader = loader_block_cls(val_source, val_adapter, loader_config).loader
    
    # 4. Load Vocab
    arrow_dir = getattr(config.data, "arrow_output_dir", "data/training_ready/asl_citizen_arrow")
    id_to_gloss = load_vocab(getattr(config.data, "vocab_path", ""), arrow_dir)
    
    # 5. Iterative Evaluation
    all_model_stats = {}
    checkpoint_results = {} # store raw results for consensus
    
    for ckpt_path in args.checkpoints:
        ckpt_name = Path(ckpt_path).parts[-3] # Usually the version/run name
        logger.info(f"Evaluating model: {ckpt_name} ({ckpt_path})")
        
        # Instantiate runner
        config_dict = config.model_dump()
        runner = DeepLearningRunner(config_dict, device=args.device)
        
        # Setup feature engineering
        feature_configs = getattr(config.data, "feature_engineering", [])
        feature_eng_blocks = []
        for conf in feature_configs:
            block_cls = get_from_registry("layers", conf["type"])
            feature_eng_blocks.append(block_cls(conf))
        runner.setup_preprocessors(None, feature_eng_blocks)
        
        # Load weights
        runner.load_checkpoint(ckpt_path)
        
        # Run inference
        raw_results = run_evaluation(runner, val_loader)
        checkpoint_results[ckpt_name] = raw_results
        
        # Analyze
        stats_df = analyze_results(raw_results, id_to_gloss, top_k=3)
        all_model_stats[ckpt_name] = stats_df
        
        # Save per-model CSV
        stats_df.to_csv(os.path.join(args.output_dir, f"stats_{ckpt_name}.csv"), index=False)
        
    # 6. Comparative Reporting
    comparison_rows = []
    
    # Use any model's gloss set as base
    base_model = list(all_model_stats.keys())[0]
    glosses = all_model_stats[base_model]['Gloss'].unique()
    
    for gloss in glosses:
        row = {"Gloss": gloss}
        for name, df in all_model_stats.items():
            model_gloss_row = df[df['Gloss'] == gloss]
            if not model_gloss_row.empty:
                row[f"{name}_Acc"] = model_gloss_row.iloc[0]['Accuracy']
                row[f"{name}_Errors"] = int(model_gloss_row.iloc[0]['Errors'])
        comparison_rows.append(row)
        
    comp_df = pd.DataFrame(comparison_rows)
    comp_df['Avg_Acc'] = comp_df[[c for c in comp_df.columns if "_Acc" in c]].mean(axis=1)
    comp_df = comp_df.sort_values(by="Avg_Acc", ascending=True)
    
    # Save comparison CSV
    comp_df.to_csv(os.path.join(args.output_dir, "comparison_report.csv"), index=False)
    
    # 7. Print Summary to Console
    print("\n" + "="*80)
    print(" MODEL ERROR ANALYSIS SUMMARY")
    print("="*80)
    
    print("\nTOP 20 HARDEST SIGNS (Average accuracy across models):")
    print(comp_df[['Gloss', 'Avg_Acc'] + [c for c in comp_df.columns if "_Acc" in c]].head(20).to_string(index=False))
    
    # Consensus Errors (Sample level)
    num_samples = len(checkpoint_results[base_model])
    all_failed_indices = []
    for i in range(num_samples):
        all_failed = True
        for name in checkpoint_results:
            if checkpoint_results[name][i]['correct']:
                all_failed = False
                break
        if all_failed:
            all_failed_indices.append(i)
            
    print(f"\nCONSENSUS ERRORS: Found {len(all_failed_indices)} samples that ALL models failed on ({len(all_failed_indices)/num_samples*100:.1f}% of validation set).")
    print("These samples likely contain noisy data or labels.")
    
    print(f"\nReports saved to: {args.output_dir}/")
    print("="*80 + "\n")

if __name__ == "__main__":
    main()
