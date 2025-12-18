import pandas as pd
from pathlib import Path
import sys

def verify_gloss(path):
    print(f"Inspecting {path}...")
    try:
        df = pd.read_parquet(path)
        if 'gloss' not in df.columns:
            print("ERROR: 'gloss' column missing!")
            print(f"Columns: {df.columns.tolist()}")
            return
            
        print("First 5 rows:")
        subset = df[['video_id', 'sentence', 'gloss']].head(5)
        print(subset)
        
        # Check uniqueness in sample
        glosses = subset['gloss'].unique()
        print(f"Unique glosses in first 5: {len(glosses)}")
        
    except Exception as e:
        print(f"Error reading parquet: {e}")

if __name__ == "__main__":
    path = Path("../../data/processed_data_test/train_data_0000.parquet")
    verify_gloss(path)
