"""
ASL Synonym Extraction Script
==============================
Mines model diagnostic outputs to automatically discover synonym groups
(signs that look physically identical but have different labels).

Methodology:
1. Parse consensus_manifest.csv for bidirectional confusion pairs (A→B AND B→A).
2. Parse stats_*.csv for high-confidence wrong predictions.
3. Auto-detect numerical variant groups (CANCEL1, CANCEL2, CANCELLATION).
4. Output synonym_groups.csv and variant_groups.csv.

Usage:
    python scripts/extract_synonyms.py --results_dir diagnostic_results
"""

import os
import sys
import re
import csv
import json
import argparse
import pandas as pd
import numpy as np
from collections import defaultdict, Counter
from pathlib import Path

def parse_args():
    parser = argparse.ArgumentParser(description="Extract synonym groups from diagnostic results")
    parser.add_argument("--results_dir", type=str, default="diagnostic_results", help="Path to diagnostic_results directory")
    parser.add_argument("--confidence_threshold", type=float, default=0.4, help="Min confidence for 'confidently wrong' detection")
    parser.add_argument("--min_occurrences", type=int, default=2, help="Min times a confusion pair must appear to be considered a synonym")
    return parser.parse_args()

def load_consensus_manifest(results_dir):
    """Parse consensus_manifest.csv to extract confusion pairs."""
    path = os.path.join(results_dir, "consensus_manifest.csv")
    if not os.path.exists(path):
        print(f"ERROR: {path} not found. Run analyze_model_errors.py first.")
        sys.exit(1)
    df = pd.read_csv(path)
    return df

def load_stats_files(results_dir):
    """Load all stats_*.csv files."""
    stats = {}
    for f in os.listdir(results_dir):
        if f.startswith("stats_") and f.endswith(".csv"):
            model_name = f.replace("stats_", "").replace(".csv", "")
            stats[model_name] = pd.read_csv(os.path.join(results_dir, f))
    return stats

def extract_bidirectional_confusions(consensus_df):
    """Find pairs where target→pred is consistent across models."""
    pair_counts = defaultdict(int)
    
    for _, row in consensus_df.iterrows():
        target = row['target']
        preds_str = str(row['predictions'])
        # Parse "model1:PRED1, model2:PRED2"
        preds = []
        for entry in preds_str.split(", "):
            if ":" in entry:
                pred = entry.split(":", 1)[1].strip()
                preds.append(pred)
        
        for pred in preds:
            if pred != target and pred != "None":
                # Normalize pair order for counting
                pair = tuple(sorted([target, pred]))
                pair_counts[pair] += 1
    
    return pair_counts

def extract_high_confidence_wrong(stats_dict, confidence_threshold=0.4):
    """Find signs where the model is confidently wrong (likely synonyms)."""
    confident_wrong = []
    for model_name, df in stats_dict.items():
        for _, row in df.iterrows():
            if row['Accuracy'] < 0.5 and row['AvgConfidence'] > confidence_threshold and row['Val_Samples'] >= 2:
                confusions = str(row.get('TopConfusions', ''))
                confident_wrong.append({
                    'Model': model_name,
                    'Gloss': row['Gloss'],
                    'Accuracy': row['Accuracy'],
                    'AvgConfidence': row['AvgConfidence'],
                    'AvgEntropy': row.get('AvgEntropy', None),
                    'Val_Samples': row['Val_Samples'],
                    'TopConfusions': confusions
                })
    return pd.DataFrame(confident_wrong)

def extract_variant_groups(all_glosses):
    """Auto-detect numerical suffix variants (CANCEL1, CANCEL2, CANCELLATION)."""
    # Strip trailing digits to find base forms
    base_map = defaultdict(list)
    for gloss in all_glosses:
        # Match patterns like WORD1, WORD2, etc.
        match = re.match(r'^(.+?)(\d+)$', gloss)
        if match:
            base = match.group(1)
            base_map[base].append(gloss)
    
    # Only keep groups with 2+ variants
    variant_groups = {base: sorted(variants) for base, variants in base_map.items() if len(variants) >= 2}
    return variant_groups

def build_synonym_groups(pair_counts, min_occurrences=2):
    """Build synonym groups from confusion pair counts using union-find."""
    # Filter to significant pairs
    significant_pairs = {pair: count for pair, count in pair_counts.items() if count >= min_occurrences}
    
    # Union-Find to merge transitive synonyms
    parent = {}
    
    def find(x):
        if x not in parent:
            parent[x] = x
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    
    for (a, b), count in significant_pairs.items():
        union(a, b)
    
    # Collect groups
    groups = defaultdict(set)
    for node in parent:
        root = find(node)
        groups[root].add(node)
    
    # Only keep groups with 2+ members
    final_groups = {root: sorted(members) for root, members in groups.items() if len(members) >= 2}
    return final_groups, significant_pairs

def main():
    args = parse_args()
    
    print("="*80)
    print(" ASL SYNONYM EXTRACTION")
    print("="*80)
    
    # 1. Load data
    consensus_df = load_consensus_manifest(args.results_dir)
    stats_dict = load_stats_files(args.results_dir)
    
    print(f"\nLoaded {len(consensus_df)} consensus errors")
    print(f"Loaded {len(stats_dict)} model stat files")
    
    # 2. Extract bidirectional confusion pairs
    pair_counts = extract_bidirectional_confusions(consensus_df)
    synonym_groups, significant_pairs = build_synonym_groups(pair_counts, args.min_occurrences)
    
    print(f"\nFound {len(significant_pairs)} significant confusion pairs (>= {args.min_occurrences} occurrences)")
    print(f"Merged into {len(synonym_groups)} synonym groups")
    
    # 3. Save synonym groups
    syn_rows = []
    for group_id, (root, members) in enumerate(synonym_groups.items()):
        for member in members:
            syn_rows.append({
                'GroupID': group_id,
                'GroupRoot': root,
                'Gloss': member,
                'GroupSize': len(members),
                'GroupMembers': " | ".join(members)
            })
    syn_df = pd.DataFrame(syn_rows)
    syn_df.to_csv(os.path.join(args.results_dir, "synonym_groups.csv"), index=False)
    print(f"Saved synonym_groups.csv ({len(syn_df)} entries across {len(synonym_groups)} groups)")
    
    # 4. Save raw confusion pairs with counts
    pair_rows = []
    for (a, b), count in sorted(significant_pairs.items(), key=lambda x: -x[1]):
        pair_rows.append({'SignA': a, 'SignB': b, 'Occurrences': count})
    pairs_df = pd.DataFrame(pair_rows)
    pairs_df.to_csv(os.path.join(args.results_dir, "confusion_pairs.csv"), index=False)
    print(f"Saved confusion_pairs.csv ({len(pairs_df)} pairs)")
    
    # 5. Extract high-confidence wrong predictions
    confident_wrong_df = extract_high_confidence_wrong(stats_dict, args.confidence_threshold)
    confident_wrong_df.to_csv(os.path.join(args.results_dir, "confident_wrong.csv"), index=False)
    print(f"Saved confident_wrong.csv ({len(confident_wrong_df)} entries)")
    
    # 6. Extract numerical variant groups
    all_glosses = set()
    for df in stats_dict.values():
        all_glosses.update(df['Gloss'].unique())
    variant_groups = extract_variant_groups(all_glosses)
    
    var_rows = []
    for base, variants in sorted(variant_groups.items()):
        for v in variants:
            var_rows.append({'Base': base, 'Variant': v, 'GroupSize': len(variants), 'AllVariants': " | ".join(variants)})
    var_df = pd.DataFrame(var_rows)
    var_df.to_csv(os.path.join(args.results_dir, "variant_groups.csv"), index=False)
    print(f"Saved variant_groups.csv ({len(variant_groups)} base forms, {len(var_df)} total variants)")
    
    # 7. Print summary
    print("\n" + "="*80)
    print(" TOP 30 CONFUSION PAIRS (by frequency)")
    print("="*80)
    print(pairs_df.head(30).to_string(index=False))
    
    print("\n" + "="*80)
    print(f" SYNONYM GROUPS ({len(synonym_groups)} groups)")
    print("="*80)
    for root, members in sorted(synonym_groups.items(), key=lambda x: -len(x[1])):
        print(f"  {' = '.join(members)}")
    
    print("\n" + "="*80)
    print(f" NUMERICAL VARIANT GROUPS ({len(variant_groups)} groups)")
    print("="*80)
    for base, variants in sorted(variant_groups.items()):
        print(f"  {base}: {', '.join(variants)}")
    
    print("\n" + "="*80 + "\n")

if __name__ == "__main__":
    main()
