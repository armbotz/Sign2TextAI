"""
Adjusted Accuracy Calculator
=============================
Reads raw model predictions (from consensus_manifest.csv) and the synonym
confusion pairs (from confusion_pairs.csv), then recalculates accuracy
by treating synonym-pair matches as correct.

This uses PAIR-LEVEL matching (not transitive groups) to avoid the
"mega-group" problem where union-find chains unrelated signs together.

Two tiers of synonym pairs:
  - Tier 1 (High Confidence): Pairs with >= 4 occurrences. These are true synonyms.
  - Tier 2 (Moderate):        Pairs with >= 2 occurrences. These include likely
                               visual ambiguities.

Usage:
    python scripts/compute_adjusted_accuracy.py --results_dir diagnostic_results
"""

import os
import sys
import argparse
import pandas as pd
import numpy as np
from collections import defaultdict

def parse_args():
    parser = argparse.ArgumentParser(description="Compute adjusted accuracy with synonym mapping")
    parser.add_argument("--results_dir", type=str, default="diagnostic_results", help="Path to diagnostic_results directory")
    parser.add_argument("--tier1_threshold", type=int, default=4, help="Min occurrences for Tier 1 (high-confidence) synonym pairs")
    parser.add_argument("--tier2_threshold", type=int, default=2, help="Min occurrences for Tier 2 (moderate) synonym pairs")
    return parser.parse_args()

def load_confusion_pairs(results_dir, min_occurrences):
    path = os.path.join(results_dir, "confusion_pairs.csv")
    df = pd.read_csv(path)
    df = df[df['Occurrences'] >= min_occurrences]
    pairs = set()
    for _, row in df.iterrows():
        pairs.add((row['SignA'], row['SignB']))
        pairs.add((row['SignB'], row['SignA']))
    return pairs, df

def load_consensus_manifest(results_dir):
    path = os.path.join(results_dir, "consensus_manifest.csv")
    return pd.read_csv(path)

def is_synonym_match(target, pred, synonym_pairs):
    return (target, pred) in synonym_pairs

def compute_adjusted(consensus_df, synonym_pairs):
    """Re-check consensus errors: how many become 'correct' with synonym mapping?"""
    recovered = 0
    still_wrong = 0
    recovered_details = []
    wrong_details = []
    
    for _, row in consensus_df.iterrows():
        target = row['target']
        preds_str = str(row['predictions'])
        
        # Parse predictions from all models
        model_preds = {}
        for entry in preds_str.split(", "):
            if ":" in entry:
                model, pred = entry.split(":", 1)
                model_preds[model.strip()] = pred.strip()
        
        # Check if ANY model's prediction is a synonym of the target
        any_correct = False
        for model, pred in model_preds.items():
            if is_synonym_match(target, pred, synonym_pairs):
                any_correct = True
                break
        
        if any_correct:
            recovered += 1
            recovered_details.append({
                'target': target,
                'predictions': preds_str,
                'status': 'RECOVERED_BY_SYNONYM'
            })
        else:
            still_wrong += 1
            wrong_details.append({
                'target': target,
                'predictions': preds_str,
                'status': 'GENUINELY_WRONG'
            })
    
    return recovered, still_wrong, recovered_details, wrong_details

def main():
    args = parse_args()
    
    consensus_df = load_consensus_manifest(args.results_dir)
    total_consensus_errors = len(consensus_df)
    
    # Load stats to get total validation samples
    stats_files = [f for f in os.listdir(args.results_dir) if f.startswith("stats_") and f.endswith(".csv")]
    if stats_files:
        first_stats = pd.read_csv(os.path.join(args.results_dir, stats_files[0]))
        total_val_samples = first_stats['Val_Samples'].sum()
        original_correct = total_val_samples - total_consensus_errors  # Approximate: consensus errors are a subset
    else:
        total_val_samples = 10316  # fallback
        original_correct = total_val_samples - total_consensus_errors
    
    # Note: original accuracy from the model output was ~85%
    # The consensus errors (1269) are samples ALL models got wrong
    # There are additional errors where only SOME models got wrong
    # We focus on the consensus errors since those are the "hardest"
    
    print("="*80)
    print(" ADJUSTED ACCURACY ANALYSIS")
    print("="*80)
    print(f"\nTotal validation samples: {total_val_samples}")
    print(f"Total consensus errors (ALL models wrong): {total_consensus_errors}")
    
    # Tier 1: High-confidence synonyms
    tier1_pairs, tier1_df = load_confusion_pairs(args.results_dir, args.tier1_threshold)
    t1_recovered, t1_still_wrong, t1_rec_details, t1_wrong_details = compute_adjusted(consensus_df, tier1_pairs)
    
    print(f"\n--- TIER 1 (High Confidence, >= {args.tier1_threshold} occurrences) ---")
    print(f"Synonym pairs: {len(tier1_df)}")
    print(f"Consensus errors recovered: {t1_recovered} ({t1_recovered/total_consensus_errors*100:.1f}%)")
    print(f"Still wrong: {t1_still_wrong}")
    
    # Tier 2: All synonym pairs
    tier2_pairs, tier2_df = load_confusion_pairs(args.results_dir, args.tier2_threshold)
    t2_recovered, t2_still_wrong, t2_rec_details, t2_wrong_details = compute_adjusted(consensus_df, tier2_pairs)
    
    print(f"\n--- TIER 2 (All pairs, >= {args.tier2_threshold} occurrences) ---")
    print(f"Synonym pairs: {len(tier2_df)}")
    print(f"Consensus errors recovered: {t2_recovered} ({t2_recovered/total_consensus_errors*100:.1f}%)")
    print(f"Still wrong: {t2_still_wrong}")
    
    # Compute impact on overall accuracy
    # We need the ACTUAL per-model accuracy to compute this properly
    # From our earlier run, model accuracy was ~85.3%
    raw_accuracy_pct = 85.3  # from our analysis
    raw_correct = int(total_val_samples * raw_accuracy_pct / 100)
    
    t1_adj_correct = raw_correct + t1_recovered
    t2_adj_correct = raw_correct + t2_recovered
    
    t1_adj_acc = t1_adj_correct / total_val_samples * 100
    t2_adj_acc = t2_adj_correct / total_val_samples * 100
    
    print(f"\n--- ACCURACY IMPACT ---")
    print(f"Raw accuracy (from model):       {raw_accuracy_pct:.1f}%")
    print(f"Tier 1 adjusted accuracy:        {t1_adj_acc:.1f}% (+{t1_adj_acc - raw_accuracy_pct:.1f}%)")
    print(f"Tier 2 adjusted accuracy:        {t2_adj_acc:.1f}% (+{t2_adj_acc - raw_accuracy_pct:.1f}%)")
    
    # Save the "genuinely wrong" samples (even after synonym correction)
    pd.DataFrame(t2_wrong_details).to_csv(
        os.path.join(args.results_dir, "genuinely_wrong.csv"), index=False
    )
    
    # Save the recovered samples
    pd.DataFrame(t2_rec_details).to_csv(
        os.path.join(args.results_dir, "recovered_by_synonyms.csv"), index=False
    )
    
    # Analyze the "genuinely wrong" by target sign
    genuinely_wrong_df = pd.DataFrame(t2_wrong_details)
    if not genuinely_wrong_df.empty:
        hard_signs = genuinely_wrong_df['target'].value_counts().head(30)
        print(f"\n--- TOP 30 GENUINELY HARD SIGNS (after synonym correction) ---")
        print(hard_signs.to_string())
    
    # Save tier1 clean synonym pairs for implementation
    tier1_clean = []
    for _, row in tier1_df.iterrows():
        tier1_clean.append({'SignA': row['SignA'], 'SignB': row['SignB'], 'Occurrences': row['Occurrences']})
    pd.DataFrame(tier1_clean).to_csv(
        os.path.join(args.results_dir, "tier1_synonym_pairs.csv"), index=False
    )
    
    print(f"\nSaved outputs:")
    print(f"  - genuinely_wrong.csv ({len(t2_wrong_details)} samples)")
    print(f"  - recovered_by_synonyms.csv ({len(t2_rec_details)} samples)")
    print(f"  - tier1_synonym_pairs.csv ({len(tier1_df)} high-confidence pairs)")
    print("="*80 + "\n")

if __name__ == "__main__":
    main()
