import pandas as pd
from pathlib import Path
# import matplotlib.pyplot as plt
import numpy as np

def inspect_file(path):
    print(f"\n--- Inspecting {path.name} ---")
    if not path.exists():
        print("File not found!")
        return

    try:
        df = pd.read_csv(path)
    except Exception as e:
        print(f"Failed to load CSV: {e}")
        return

    print(f"Shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")

    # Identify Key Columns
    # Assuming 'VIDEO_ID' or 'SENTENCE_NAME' exists to link.
    # Assuming 'GLOSS' or similar column exists.
    
    potential_gloss_cols = [c for c in df.columns if 'gloss' in c.lower()]
    potential_sent_cols = [c for c in df.columns if 'sentence' in c.lower() and 'id' not in c.lower() and 'name' not in c.lower()]
    
    if not potential_gloss_cols:
        print("WARNING: Could not identify a 'gloss' column.")
        print("First 3 rows:")
        print(df.head(3))
        return
        
    gloss_col = potential_gloss_cols[0]
    print(f"Identified Gloss Column: '{gloss_col}'")
    
    process_cols = [gloss_col]
    if potential_sent_cols:
        sent_col = potential_sent_cols[0]
        print(f"Identified Sentence Column: '{sent_col}'")
        process_cols.append(sent_col)
    
    # 1. Check Missing
    missing = df[gloss_col].isna().sum()
    empty = (df[gloss_col] == "").sum()
    print(f"Missing Glosses (NaN): {missing}")
    print(f"Empty Glosses (String): {empty}")
    
    if missing > 0 or empty > 0:
        print("Sample missing/empty:")
        print(df[df[gloss_col].isna() | (df[gloss_col] == "")].head())

    # 2. Stats
    # Drop NaNs for stats
    clean_df = df.dropna(subset=[gloss_col])
    
    # Lengths (Words/Chars)
    clean_df['gloss_len_char'] = clean_df[gloss_col].astype(str).str.len()
    clean_df['gloss_len_word'] = clean_df[gloss_col].astype(str).str.split().str.len()
    
    print(f"\nGloss Stats (n={len(clean_df)}):")
    print(f"  Mean Char Len: {clean_df['gloss_len_char'].mean():.2f}")
    print(f"  Mean Word Len: {clean_df['gloss_len_word'].mean():.2f}")
    
    if len(process_cols) > 1:
        s_col = process_cols[1]
        clean_df['sent_len_char'] = clean_df[s_col].astype(str).str.len()
        clean_df['sent_len_word'] = clean_df[s_col].astype(str).str.split().str.len()
        
        print(f"Sentence Stats:")
        print(f"  Mean Char Len: {clean_df['sent_len_char'].mean():.2f}")
        print(f"  Mean Word Len: {clean_df['sent_len_word'].mean():.2f}")
        
        clean_df['ratio'] = clean_df['gloss_len_word'] / clean_df['sent_len_word']
        print(f"  Mean Ratio (Gloss/Sent words): {clean_df['ratio'].mean():.2f}")
        
        # Check for Identity
        # gloss == sentence (means no translation happened)
        # Normalize (lower, strip)
        exact_matches = (clean_df[gloss_col].str.lower().str.strip() == clean_df[s_col].str.lower().str.strip()).sum()
        print(f"  Exact Matches (Gloss == Sentence): {exact_matches} ({exact_matches/len(clean_df)*100:.1f}%)")

def main():
    root = Path("../../data/How2Sign")
    
    # Paths based on user description
    train_path = root / "train_raw_videos/how2sign_gloss_train.csv"
    val_path = root / "val_raw_videos/how2sign_gloss_val.csv"
    
    inspect_file(train_path)
    inspect_file(val_path)

if __name__ == "__main__":
    main()
