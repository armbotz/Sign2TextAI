"""
analyze_glosses.py — Analyze gloss vocabularies across datasets.

Reports:
  - Unique gloss counts per dataset
  - Vocabulary overlap between How2Sign and ASL Citizen
  - Case normalization issues
  - Split-level statistics

Usage:
    python scripts/data_analysis/analyze_glosses.py \
        --h2s_csv data/How2Sign/train_raw_videos/how2sign_gloss_train.csv \
        --h2s_val_csv data/How2Sign/val_raw_videos/how2sign_gloss_val.csv \
        --asl_splits_dir data/ASLCitizen/ASL_Citizen/splits
"""

import argparse
import sys
from pathlib import Path

import pandas as pd


def analyze_glosses(
    h2s_csv: str,
    h2s_val_csv: str,
    asl_splits_dir: str,
) -> None:
    """Analyze gloss vocabularies across How2Sign and ASL Citizen datasets."""
    print(f"\n{'='*60}")
    print(f"  Gloss Vocabulary Analysis")
    print(f"{'='*60}\n")

    # --- How2Sign ---
    h2s_words = set()
    h2s_total_sentences = 0

    for csv_path in [h2s_csv, h2s_val_csv]:
        p = Path(csv_path)
        if not p.exists():
            print(f"  [WARN] Not found: {p}")
            continue
        df = pd.read_csv(str(p))
        glosses = df["GLOSS"].dropna().tolist()
        h2s_total_sentences += len(glosses)
        for seq in glosses:
            for word in str(seq).split():
                h2s_words.add(word.upper().strip())

    print(f"  How2Sign:")
    print(f"    Total sentences: {h2s_total_sentences}")
    print(f"    Unique gloss tokens: {len(h2s_words)}")
    print(f"    Sample: {sorted(list(h2s_words))[:15]}")

    # --- ASL Citizen ---
    asl_dir = Path(asl_splits_dir)
    asl_dfs = []
    for split in ["train", "val", "test"]:
        csv_path = asl_dir / f"{split}.csv"
        if csv_path.exists():
            df = pd.read_csv(str(csv_path))
            df["split"] = split
            asl_dfs.append(df)
            print(f"\n  ASL Citizen {split}: {len(df)} videos")

    if not asl_dfs:
        print("  [WARN] No ASL Citizen CSV files found.")
        return

    asl_all = pd.concat(asl_dfs, ignore_index=True)
    asl_glosses_raw = set(asl_all["Gloss"].dropna().unique())
    asl_glosses_upper = {g.upper().strip() for g in asl_glosses_raw}
    asl_glosses_lower = {g.lower().strip() for g in asl_glosses_raw}

    print(f"\n  ASL Citizen (combined):")
    print(f"    Total videos: {len(asl_all)}")
    print(f"    Unique glosses (raw): {len(asl_glosses_raw)}")
    print(f"    Unique glosses (uppercased): {len(asl_glosses_upper)}")
    print(f"    Unique glosses (lowercased): {len(asl_glosses_lower)}")

    # Case issues
    mixed_case = [g for g in asl_glosses_raw if g != g.upper() and g != g.lower()]
    if mixed_case:
        print(f"    Mixed-case glosses ({len(mixed_case)}): {mixed_case[:10]}")
    else:
        print(f"    No mixed-case issues detected.")

    # --- Overlap ---
    overlap = h2s_words & asl_glosses_upper
    print(f"\n  Vocabulary Overlap (case-insensitive):")
    print(f"    How2Sign tokens: {len(h2s_words)}")
    print(f"    ASL Citizen glosses: {len(asl_glosses_upper)}")
    print(f"    Shared: {len(overlap)} ({len(overlap)/max(len(asl_glosses_upper),1)*100:.1f}% of ASL Citizen)")
    print(f"    Sample shared: {sorted(list(overlap))[:15]}")

    only_asl = asl_glosses_upper - h2s_words
    print(f"    ASL Citizen only: {len(only_asl)}")
    print(f"    Sample ASL-only: {sorted(list(only_asl))[:15]}")

    print(f"\n{'='*60}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze gloss vocabularies")
    parser.add_argument("--h2s_csv", required=True, help="Path to How2Sign train gloss CSV")
    parser.add_argument("--h2s_val_csv", required=True, help="Path to How2Sign val gloss CSV")
    parser.add_argument("--asl_splits_dir", required=True, help="Path to ASL Citizen splits directory")
    args = parser.parse_args()
    analyze_glosses(args.h2s_csv, args.h2s_val_csv, args.asl_splits_dir)
