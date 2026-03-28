"""
Advanced Model Error Analysis Script
====================================

This script performs deep statistical diagnostics on ASL sign classification models.
It identifies consistently misclassified signs, correlates accuracy with training
distribution (Train/Test/Val), and calculates prediction uncertainty (Entropy).

How to use:
-----------
1. Run the script pointing to a config file and one or more checkpoints:
   python scripts/analyze_model_errors.py --config config/asl_signnet_v16a_ctr_conformer_best.yaml --checkpoints experiments/2026-03-08/asl_signnet_v16a_ctr_v001/checkpoints/best_val_Accuracy.ckpt experiments/2026-03-07/asl_signnet_v16a_ctr_v007/checkpoints/best_val_Accuracy.ckpt

2. The script will generate:
   - console: Statistical summary including Pearson Correlation (Sample Count vs Acc).
   - diagnostic_results/stats_[MODEL].csv: Detailed per-gloss stats including Train volume.
   - diagnostic_results/comparison_report.csv: Side-by-side accuracy comparison.
   - diagnostic_results/consensus_manifest.csv: IDs of samples ALL models failed on.

Statistical Interpretation:
---------------------------
- Statistical Correlation (r): 
    * r > 0.6: "Data Scarcity" - You need more training samples for the hard signs.
    * r < 0.3: "Model Difficulty" - The bottleneck is the architecture or label noise.
- AvgEntropy:
    * High: Model is guessing (visual ambiguity).
    * Low + Wrong: Model is "confidently wrong" (likely label noise in dataset).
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

# Add project root to path for imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from src.core.config import load_config
from src.core.registry import auto_discover, get as get_from_registry
from src.engine.runners.deep_learning import DeepLearningRunner

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("ErrorAnalysis")

def parse_args():
    parser = argparse.ArgumentParser(description="Advanced Model Error Analysis")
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
    return {v: k for k, v in vocab.items()}

def get_train_distribution(csv_splits_dir: str) -> Dict[str, Dict[str, int]]:
    dist = {}
    for split in ["train", "test", "val"]:
        path = os.path.join(csv_splits_dir, f"{split}.csv")
        if not os.path.exists(path):
            logger.warning(f"Split file {path} not found.")
            continue
        try:
            df = pd.read_csv(path)
            # Find the gloss column case-insensitively
            gloss_col = None
            for col in df.columns:
                if col.lower() == 'gloss':
                    gloss_col = col
                    break
            if not gloss_col:
                gloss_col = df.columns[1] # fallback to 2nd column
                
            counts = df[gloss_col].value_counts().to_dict()
            dist[split] = counts
            logger.info(f"Loaded {len(counts)} glosses from {split}.csv")
        except Exception as e:
            logger.warning(f"Failed to parse {path}: {e}")
    return dist

def calculate_entropy(probs: torch.Tensor) -> torch.Tensor:
    return -torch.sum(probs * torch.log(probs + 1e-9), dim=-1)

def inject_dynamic_dims(config):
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
                    ltype = layer.get("type", "")
                    if ltype in ["FeatureNormalizationBlock", "LinearBlock"]:
                        if layer.get("in_dim") == expected_old_dim:
                            layer["in_dim"] = in_dim
                    elif ltype == "ParallelStreamsBlock":
                        layer["in_dim"] = in_dim
                        for stream in layer.get("streams", []):
                            inject_in_dim(stream.get("layers", []), expected_old_dim)
            inject_in_dim(config.model.layers, meta.get("total_channels", 28))
    except Exception as e:
        logger.warning(f"Failed to calculate dynamic in_dim: {e}")

@torch.no_grad()
def run_evaluation(runner: DeepLearningRunner, loader: torch.utils.data.DataLoader) -> List[Dict[str, Any]]:
    runner.model.eval()
    results = []
    pbar = tqdm(loader, desc="Running Inference")
    for batch in pbar:
        kp = batch["keypoints"].to(runner.device, non_blocking=True)
        targets = batch["class_id"].to(runner.device, non_blocking=True)
        video_ids = batch.get("video_id", [None] * targets.size(0))
        if runner.feature_engineering_blocks:
            for block in runner.feature_engineering_blocks:
                kp = block(kp)
        logits = runner.model(kp)
        if logits.dim() == 4: logits = torch.mean(logits, dim=[1, 2])
        elif logits.dim() == 3: logits = torch.mean(logits, dim=1)
        probs = torch.softmax(logits, dim=-1)
        confidences, preds = torch.max(probs, dim=-1)
        entropies = calculate_entropy(probs)
        for i in range(targets.size(0)):
            results.append({
                "target": targets[i].item(),
                "predict": preds[i].item(),
                "confidence": confidences[i].item(),
                "entropy": entropies[i].item(),
                "correct": (preds[i] == targets[i]).item(),
                "video_id": video_ids[i]
            })
    return results

def analyze_results(results, id_to_gloss, train_dist, top_k=3):
    df = pd.DataFrame(results)
    stats = []
    for target_id in df['target'].unique():
        target_df = df[df['target'] == target_id]
        total_val = len(target_df)
        correct = target_df['correct'].sum()
        acc = correct / total_val if total_val > 0 else 0
        gloss = id_to_gloss.get(target_id, f"ID_{target_id}")
        train_c = train_dist.get("train", {}).get(gloss, 0)
        test_c = train_dist.get("test", {}).get(gloss, 0)
        incorrect_df = target_df[target_df['correct'] == False]
        confusions = []
        if not incorrect_df.empty:
            counts = incorrect_df['predict'].value_counts().head(top_k)
            for pid, c in counts.items():
                confusions.append(f"{id_to_gloss.get(pid, f'ID_{pid}')} ({c})")
        stats.append({
            "Gloss": gloss,
            "TargetID": target_id,
            "Train_Samples": train_c,
            "Test_Samples": test_c,
            "Val_Samples": total_val,
            "Accuracy": acc,
            "Errors": total_val - correct,
            "TopConfusions": ", ".join(confusions),
            "AvgConfidence": target_df['confidence'].mean(),
            "AvgEntropy": target_df['entropy'].mean()
        })
    return pd.DataFrame(stats)

def main():
    args = parse_args()
    auto_discover("src")
    os.makedirs(args.output_dir, exist_ok=True)
    config = load_config(args.config)
    inject_dynamic_dims(config)
    from src.data.adapters.runtime import RuntimeDataAdapter
    from src.data.normalizer import PoseNormalizer
    norm_cfg = getattr(config.data, "normalize", False)
    mode = norm_cfg if isinstance(norm_cfg, str) else "center_only"
    val_adapter = RuntimeDataAdapter(tokenizer=None, normalizer=PoseNormalizer(mode=mode) if norm_cfg else None,
                                   task_mode="classification", augmentations=None,
                                   config=config.data.model_dump() if hasattr(config.data, "model_dump") else dict(config.data))
    if hasattr(val_adapter, "return_ids"): val_adapter.return_ids = True
    val_source = get_from_registry("blocks", "ArrowSourceBlock")({"arrow_path": config.data.val_path, "split": "val"})
    val_loader = get_from_registry("blocks", "RuntimeLoaderBlock")(val_source, val_adapter, {"batch_size": config.data.batch_size, "num_workers": config.system.num_workers, "shuffle": False, "sampler": "bucket"}).loader
    arrow_dir = getattr(config.data, "arrow_output_dir", "data/training_ready/asl_citizen_arrow")
    id_to_gloss = load_vocab(getattr(config.data, "vocab_path", ""), arrow_dir)
    csv_splits_dir = getattr(config.data, "csv_splits_dir", "")
    train_dist = get_train_distribution(csv_splits_dir) if csv_splits_dir else {}
    all_model_stats = {}
    checkpoint_results = {}
    for ckpt_path in args.checkpoints:
        name = Path(ckpt_path).parts[-3]
        logger.info(f"Evaluating {name}")
        runner = DeepLearningRunner(config.model_dump(), device=args.device)
        feature_configs = getattr(config.data, "feature_engineering", [])
        feature_eng_blocks = [get_from_registry("layers", c["type"])(c) for c in feature_configs]
        runner.setup_preprocessors(None, feature_eng_blocks)
        runner.load_checkpoint(ckpt_path)
        raw = run_evaluation(runner, val_loader)
        checkpoint_results[name] = raw
        stats_df = analyze_results(raw, id_to_gloss, train_dist, top_k=3)
        all_model_stats[name] = stats_df
        stats_df.to_csv(os.path.join(args.output_dir, f"stats_{name}.csv"), index=False)
    comparison_rows = []
    base_model = list(all_model_stats.keys())[0]
    for gloss in all_model_stats[base_model]['Gloss'].unique():
        row_base = all_model_stats[base_model][all_model_stats[base_model]['Gloss'] == gloss].iloc[0]
        row = {"Gloss": gloss, "Train_Samples": row_base["Train_Samples"], "Test_Samples": row_base["Test_Samples"], "Val_Samples": row_base["Val_Samples"]}
        for name, df in all_model_stats.items():
            model_row = df[df['Gloss'] == gloss]
            if not model_row.empty:
                row[f"{name}_Acc"] = model_row.iloc[0]['Accuracy']
                row[f"{name}_Errors"] = int(model_row.iloc[0]['Errors'])
        comparison_rows.append(row)
    comp_df = pd.DataFrame(comparison_rows)
    acc_cols = [c for c in comp_df.columns if "_Acc" in c]
    comp_df['Avg_Acc'] = comp_df[acc_cols].mean(axis=1)
    comp_df = comp_df.sort_values(by="Avg_Acc", ascending=True)
    comp_df['Total_Historical'] = comp_df['Train_Samples'] + comp_df['Test_Samples']
    correlation = comp_df['Total_Historical'].corr(comp_df['Avg_Acc'])
    comp_df.to_csv(os.path.join(args.output_dir, "comparison_report.csv"), index=False)
    consensus = []
    num_samples = len(checkpoint_results[base_model])
    for i in range(num_samples):
        all_failed = True
        sample = checkpoint_results[base_model][i]
        for name in checkpoint_results:
            if checkpoint_results[name][i]['correct']: all_failed = False; break
        if all_failed:
            consensus.append({"video_id": sample.get("video_id", f"idx_{i}"), "target": id_to_gloss.get(sample["target"], sample["target"]),
                              "predictions": ", ".join([f"{n}:{id_to_gloss.get(checkpoint_results[n][i]['predict'])}" for n in checkpoint_results])})
    pd.DataFrame(consensus).to_csv(os.path.join(args.output_dir, "consensus_manifest.csv"), index=False)
    print("\n" + "="*80 + "\n ADVANCED MODEL ERROR ANALYSIS SUMMARY\n" + "="*80)
    print(f"\nSTATISTICAL CORRELATION (Sample Count vs Acc): {correlation:.3f}")
    if correlation > 0.6: print("Conclusion: Strong correlation. ACCURACY IS LIMITED BY DATA VOLUME.")
    elif correlation > 0.3: print("Conclusion: Moderate correlation. More data will help, but architecture matters.")
    elif not np.isnan(correlation): print("Conclusion: Weak correlation. THE BOTTLENECK IS ARCHITECTURE OR LABEL NOISE.")
    else: print("Conclusion: Correlation could not be calculated (Check if Train_Samples are all 0).")
    print("\nTOP 20 HARDEST SIGNS (Sorted by Avg_Acc):")
    print(comp_df[['Gloss', 'Train_Samples', 'Test_Samples', 'Val_Samples', 'Avg_Acc'] + acc_cols].head(20).to_string(index=False))
    print(f"\nCONSENSUS ERRORS: Found {len(consensus)} samples failed by ALL models ({len(consensus)/num_samples*100:.1f}%)")
    print(f"Manifest saved to: {args.output_dir}/consensus_manifest.csv\n" + "="*80 + "\n")

if __name__ == "__main__": main()
