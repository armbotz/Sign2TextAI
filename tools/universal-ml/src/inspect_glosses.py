import pyarrow.parquet as pq
from pathlib import Path
from collections import Counter
import glob
import sys

def inspect_glosses(data_root="data/processed_data"):
    # Find parquets
    files = glob.glob(f"{data_root}/*.parquet")
    if not files:
        print(f"No parquet files found in {data_root}")
        return

    print(f"Found {len(files)} parquet files. Inspecting {files[0]}...")
    
    # Check Columns
    try:
        table = pq.read_table(files[0])
        cols = table.column_names
        print(f"Columns: {cols}")
        if 'gloss' not in cols:
            print("❌ ERROR: 'gloss' column NOT found in parquet!")
            return
    except Exception as e:
        print(f"Error reading file: {e}")
        return

    # Scan for Characters
    char_counter = Counter()
    sample_glosses = []
    
    print("Scanning glosses for special characters...")
    limit = 10 
    processed = 0
    
    for f in files[:limit]: # Check first 10 files
        try:
            t = pq.read_table(f, columns=['gloss'])
            glosses = t['gloss'].to_pylist()
            
            for g in glosses:
                if g is None: continue
                g_str = str(g)
                if processed < 5:
                    sample_glosses.append(g_str)
                
                # Count chars
                char_counter.update(g_str)
                processed += 1
                
        except Exception as e:
            print(f"Error reading {f}: {e}")

    print("\n--- Sample Glosses ---")
    for s in sample_glosses:
        print(f"'{s}'")

    print("\n--- Character Stats ---")
    sorted_chars = sorted(char_counter.keys())
    print(f"Unique Characters found: {sorted_chars}")
    
    # Check specifically for troublesome ones
    trouble = ['\t', '\n', '|', '[', ']', '<', '>']
    found_trouble = [c for c in trouble if c in char_counter]
    if found_trouble:
        print(f"⚠️ Warning: Found special characters: {found_trouble}")
    else:
        print("✅ No control characters found.")

if __name__ == "__main__":
    inspect_glosses()
