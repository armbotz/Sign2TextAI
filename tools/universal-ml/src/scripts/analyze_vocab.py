
import pyarrow.parquet as pq
from pathlib import Path
from collections import Counter
import json
import glob
import os
from tqdm import tqdm

def analyze_vocab(data_root="data/processed_data", report_dir="tools/universal-ml/reports/vocab_analysis"):
    # Setup
    Path(report_dir).mkdir(parents=True, exist_ok=True)
    all_files = sorted(glob.glob(f"{data_root}/*.parquet"))
    
    train_files = [f for f in all_files if "train_" in Path(f).name]
    val_files = [f for f in all_files if "val_" in Path(f).name]
    
    if not train_files:
        print("No TRAIN parquet files found!")
        return

    print(f"Found {len(train_files)} Train shards and {len(val_files)} Val shards.")
    
    # Counters
    train_gloss_counts = Counter()
    
    # Store glosses for coverage analysis
    # structure: {'train': [[g1, g2], ...], 'val': [[g1, g2], ...]}
    dataset_glosses = {'train': [], 'val': []}
    
    # 1. Scan TRAIN (Compute Vocab)
    print("Scanning TRAIN Files...")
    for f in tqdm(train_files, desc="Train Shards"):
        try:
            t = pq.read_table(f, columns=['gloss'])
            gloss_list = t['gloss'].to_pylist()
            for g in gloss_list:
                if g is None: 
                    dataset_glosses['train'].append([])
                    continue
                g_str = str(g).strip()
                tokens = g_str.split()
                train_gloss_counts.update(tokens)
                dataset_glosses['train'].append(tokens)
        except Exception as e:
            print(f"Error reading {f}: {e}")
            
    # 2. Scan VAL (Just Store)
    print("Scanning VAL Files...")
    for f in tqdm(val_files, desc="Val Shards"):
        try:
            t = pq.read_table(f, columns=['gloss'])
            gloss_list = t['gloss'].to_pylist()
            for g in gloss_list:
                if g is None: 
                    dataset_glosses['val'].append([])
                    continue
                g_str = str(g).strip()
                tokens = g_str.split()
                # Do NOT update train_gloss_counts! Val shouldn't influence vocab choice.
                dataset_glosses['val'].append(tokens)
        except Exception as e:
            print(f"Error reading {f}: {e}")

    # 3. Save Stats
    print(f"Total Unique Glosses (Train): {len(train_gloss_counts)}")
    
    stats = {
        "total_unique_glosses_train": len(train_gloss_counts),
        "total_train_videos": len(dataset_glosses['train']),
        "total_val_videos": len(dataset_glosses['val']),
        "top_glosses": train_gloss_counts.most_common(500)
    }
    
    stats_path = Path(report_dir) / "vocab_stats.json"
    with open(stats_path, 'w') as f:
        json.dump(stats, f, indent=2)
    print(f"Saved stats to {stats_path}")

    # 4. Analyze Coverage for Top-N (Based on TRAIN frequency)
    n_levels = [10, 20, 50, 100, 200, 500, 1000]
    
    coverage_lines = []
    coverage_lines.append(f"Train Videos: {len(dataset_glosses['train'])}")
    coverage_lines.append(f"Val Videos:   {len(dataset_glosses['val'])}")
    coverage_lines.append("-" * 60)
    coverage_lines.append(f"{'N':<5} | {'Train Cover':<20} | {'Val Cover':<20}")
    coverage_lines.append("-" * 60)
    
    print("-" * 60)
    print(f"{'N':<5} | {'Train Cover':<20} | {'Val Cover':<20}")
    print("-" * 60)

    for N in n_levels:
        # Define Vocab from Train Top-N
        top_n_list = [word for word, count in train_gloss_counts.most_common(N)]
        top_n_set = set(top_n_list)
        
        # Check Coverage
        def get_coverage(sequences):
            valid = 0
            for vid in sequences:
                if not vid: continue
                if set(vid).issubset(top_n_set):
                    valid += 1
            return valid

        train_valid = get_coverage(dataset_glosses['train'])
        val_valid = get_coverage(dataset_glosses['val'])
        
        train_pct = (train_valid / len(dataset_glosses['train'])) * 100 if dataset_glosses['train'] else 0
        val_pct = (val_valid / len(dataset_glosses['val'])) * 100 if dataset_glosses['val'] else 0
        
        line = f"{N:<5} | {train_valid:<5} ({train_pct:.2f}%)       | {val_valid:<5} ({val_pct:.2f}%)"
        coverage_lines.append(line)
        print(line)

    report_path = Path(report_dir) / "coverage_report.txt"
    with open(report_path, 'w') as f:
        f.write("\n".join(coverage_lines))
    print(f"Saved coverage report to {report_path}")

if __name__ == "__main__":
    analyze_vocab()
