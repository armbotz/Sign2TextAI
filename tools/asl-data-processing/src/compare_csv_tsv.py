import pandas as pd
from pathlib import Path
import numpy as np

def compare_files(original_path, converted_path, label):
    print(f"\n--- Comparing {label} ---")
    print(f"Original:  {original_path}")
    print(f"Converted: {converted_path}")
    
    if not original_path.exists():
        print(f"ERROR: Original file not found: {original_path}")
        return
    if not converted_path.exists():
        print(f"ERROR: Converted file not found: {converted_path}")
        return

    # Load Original (TSV)
    try:
        df_orig = pd.read_csv(original_path, sep='\t')
    except Exception as e:
        print(f"Failed to load Original: {e}")
        return

    # Load Converted (CSV)
    try:
        df_conv = pd.read_csv(converted_path)
    except Exception as e:
        print(f"Failed to load Converted: {e}")
        return
        
    print(f"Original Shape:  {df_orig.shape}")
    print(f"Converted Shape: {df_conv.shape}")
    
    # 1. Row Count Check
    if len(df_orig) != len(df_conv):
        print(f"MISMATCH: Row counts differ! {len(df_orig)} vs {len(df_conv)}")
    else:
        print("MATCH: Row counts identical.")
        
    # 2. Sentence Length Stats
    # Assuming 'SENTENCE' column exists
    if 'SENTENCE' in df_orig.columns and 'SENTENCE' in df_conv.columns:
        # Calculate lengths
        df_orig['len'] = df_orig['SENTENCE'].astype(str).str.len()
        df_conv['len'] = df_conv['SENTENCE'].astype(str).str.len()
        
        print("\nLength Statistics (Characters):")
        print(f"  Original:  Mean={df_orig['len'].mean():.4f}, Min={df_orig['len'].min()}, Max={df_orig['len'].max()}")
        print(f"  Converted: Mean={df_conv['len'].mean():.4f}, Min={df_conv['len'].min()}, Max={df_conv['len'].max()}")
        
        if (df_orig['len'].mean() == df_conv['len'].mean() and 
            df_orig['len'].min() == df_conv['len'].min() and 
            df_orig['len'].max() == df_conv['len'].max()):
            print("MATCH: Length statistics are EXACTLY the same.")
        else:
            print("MISMATCH: Length statistics differ.")
            
        # 3. Exact Content Check
        # Sort by VIDEO_ID to ensure alignment if order changed (unlikely but safe)
        if 'VIDEO_ID' in df_orig.columns:
            df_orig = df_orig.sort_values('VIDEO_ID').reset_index(drop=True)
            df_conv = df_conv.sort_values('VIDEO_ID').reset_index(drop=True)
            
            # Compare strings directly
            # Normalize: strip whitespace just in case CSV logic did that
            s_orig = df_orig['SENTENCE'].astype(str).str.strip()
            s_conv = df_conv['SENTENCE'].astype(str).str.strip()
            
            matches = (s_orig == s_conv).sum()
            print(f"\nExact Sentence Matches: {matches} / {len(df_orig)}")
            
            if matches != len(df_orig):
                print("MISMATCH DETECTED!")
                # Show first mismatch
                mismatch_mask = s_orig != s_conv
                if mismatch_mask.any():
                    idx = mismatch_mask.idxmax()
                    print(f"First Mismatch at index {idx} (VideoID: {df_orig.loc[idx, 'VIDEO_ID']}):")
                    print(f"  Orig: '{df_orig.loc[idx, 'SENTENCE']}'")
                    print(f"  Conv: '{df_conv.loc[idx, 'SENTENCE']}'")
            else:
                print("MATCH: All sentences content exactly match.")
    else:
        print("ERROR: 'SENTENCE' column missing in one of the files.")

import argparse

def main():
    parser = argparse.ArgumentParser(description="Compare input CSV against original TSV to check for corruption.")
    parser.add_argument("csv_path", type=str, help="Absolute path to the CSV file to check")
    args = parser.parse_args()
    
    csv_path = Path(args.csv_path)
    if not csv_path.exists():
        print(f"Error: Input file not found: {csv_path}")
        return

    # Load input to check length
    try:
        print(f"Loading input: {csv_path}")
        df_input = pd.read_csv(csv_path)
        input_len = len(df_input)
        print(f"Input Rows: {input_len}")
    except Exception as e:
        print(f"Error loading input CSV: {e}")
        return

    # Define Originals
    root = Path("../../data")
    orig_train = root / "How2Sign/train_raw_videos/how2sign_realigned_train.csv"
    orig_val = root / "How2Sign/val_raw_videos/how2sign_realigned_val.csv"
    
    # Heuristic for detection
    # Train is approx 31165
    # Val is approx 1741
    
    target_orig = None
    label = ""
    
    if abs(input_len - 31165) < 100:
        target_orig = orig_train
        label = "TRAIN SET"
    elif abs(input_len - 1741) < 100:
        target_orig = orig_val
        label = "VAL SET"
    else:
        print("Could not auto-detect dataset split based on row count.")
        print(f"Input has {input_len} rows. Expected ~31165 (Train) or ~1741 (Val).")
        print("Checking against both just in case...")
        
        compare_files(orig_train, csv_path, "TRAIN SET (Forced Check)")
        compare_files(orig_val, csv_path, "VAL SET (Forced Check)")
        return

    compare_files(target_orig, csv_path, label)

if __name__ == "__main__":
    main()
