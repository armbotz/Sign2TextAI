
import pyarrow.parquet as pq
import pandas as pd
import sys

def inspect(file_path):
    print(f"Reading {file_path}...")
    try:
        table = pq.read_table(file_path, columns=['sentence', 'length'])
        df = table.to_pandas()
        
        print(f"Total rows: {len(df)}")
        print("Sample rows:")
        print(df[['sentence', 'length']].head(10))
        
        # Check for empty or very short sentences
        empty = df[df['sentence'].str.len() == 0]
        print(f"Empty sentences: {len(empty)}")
        
        # Check frames per word
        df['words'] = df['sentence'].apply(lambda x: len(str(x).split()))
        df['fpw'] = df['length'] / df['words'].replace(0, 1) # Avoid div/0
        
        print("\nHigh FPW (Potential Outliers):")
        high_fpw = df[df['fpw'] > 12] # 3.91 * 3 approx 11.7
        print(f"Count > 12 FPW: {len(high_fpw)} ({len(high_fpw)/len(df)*100:.2f}%)")
        print(high_fpw[['sentence', 'length', 'words', 'fpw']].head(10))
        
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    inspect("data/processed_data/train_data_0000.parquet")
