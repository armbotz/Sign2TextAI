import pandas as pd
from pathlib import Path
import csv

def convert_to_csv(src_path, dest_path):
    print(f"Converting {src_path} -> {dest_path}")
    if not src_path.exists():
        print(f"Error: Source file not found: {src_path}")
        return
        
    try:
        # Load as TSV
        df = pd.read_csv(src_path, sep='\t')
        print(f"Loaded TSV. Shape: {df.shape}")
        
        # Save as CSV with quoting to handle commas in content
        # quoting=csv.QUOTE_MINIMAL is default for to_csv but we can force it or be specific
        # QUOTE_NONNUMERIC is good for Excel.
        df.to_csv(dest_path, index=False, sep=',', quoting=csv.QUOTE_MINIMAL)
        print(f"Saved CSV to {dest_path}")
        
    except Exception as e:
        print(f"Error converting: {e}")

def main():
    # Root relative to tools/asl-data-processing/src is ../../
    # But CWD is tools/asl-data-processing/
    data_root = Path("../../data")
    
    files = [
        (
            data_root / "How2Sign/train_raw_videos/how2sign_realigned_train.csv",
            data_root / "excel_ready_train.csv"
        ),
        (
            data_root / "How2Sign/val_raw_videos/how2sign_realigned_val.csv",
            data_root / "excel_ready_val.csv"
        )
    ]
    
    for src, dest in files:
        convert_to_csv(src, dest)

if __name__ == "__main__":
    main()
