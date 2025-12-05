import argparse
import yaml
import pandas as pd
import numpy as np
import pyarrow.parquet as pq
from pathlib import Path
from tqdm import tqdm

def load_data(path: Path):
    try:
        table = pq.read_table(path, columns=['length', 'sentence', 'video_id'])
        return table.to_pandas()
    except Exception as e:
        print(f"❌ Failed to read {path}: {e}")
        return pd.DataFrame()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to analysis config yaml")
    parser.add_argument("--dir", required=True, help="Directory containing processed shards")
    args = parser.parse_args()
    
    # Load Config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
        
    thresholds = config['analysis']['thresholds']
    
    # Load Data
    files = list(Path(args.dir).rglob("*.parquet"))
    print(f"Found {len(files)} shards. Loading data...")
    
    all_data = []
    for p in tqdm(files, desc="Loading Shards"):
        df = load_data(p)
        if not df.empty:
            all_data.append(df)
            
    if not all_data:
        print("No data found!")
        return
        
    full_df = pd.concat(all_data, ignore_index=True)
    N = len(full_df)
    
    # Precompute Metrics
    full_df['word_count'] = full_df['sentence'].apply(lambda x: len(str(x).split()))
    full_df['frames'] = full_df['length']
    full_df = full_df[full_df['word_count'] > 0] # Filter empty
    
    total_frames = full_df['frames'].sum()
    total_words = full_df['word_count'].sum()
    global_avg_fpw = total_frames / total_words
    
    full_df['expected_frames'] = full_df['word_count'] * global_avg_fpw
    
    print("\n" + "="*60)
    print(f"DATA CLEANING ANALYSIS")
    print("="*60)
    print(f"Total Sentences: {N:,}")
    print(f"Global Avg FPW:  {global_avg_fpw:.2f}")
    print("-" * 60)
    
    print(f"{'Threshold':<10} | {'Strategy':<8} | {'Affected':<8} | {'% Data':<8} | {'Frames Lost':<12} | {'% Frames':<8} | {'Max Frames':<10} | {'>400 Fr %':<10}")
    print("-" * 115)
    
    results = []
    
    for t in thresholds:
        limit = t * full_df['expected_frames']
        is_outlier = full_df['frames'] > limit
        num_outliers = is_outlier.sum()
        pct_outliers = (num_outliers / N) * 100
        
        # Strategy: DROP
        # We lose all frames from outlier sentences
        drop_frames_lost = full_df.loc[is_outlier, 'frames'].sum()
        drop_pct_lost = (drop_frames_lost / total_frames) * 100
        
        # Max frames after drop (max of non-outliers)
        if (~is_outlier).any():
            remaining_frames = full_df.loc[~is_outlier, 'frames']
            drop_max_frames = remaining_frames.max()
            # Count > 400 in remaining
            drop_gt_400_count = (remaining_frames > 400).sum()
            drop_gt_400_pct = (drop_gt_400_count / N) * 100
        else:
            drop_max_frames = 0
            drop_gt_400_pct = 0.0
        
        print(f"{t:<10.1f} | {'DROP':<8} | {num_outliers:<8} | {pct_outliers:<8.2f} | {drop_frames_lost:<12,.0f} | {drop_pct_lost:<8.2f} | {drop_max_frames:<10.0f} | {drop_gt_400_pct:<10.2f}")
        
        results.append({
            'threshold': t,
            'strategy': 'drop',
            'affected_count': num_outliers,
            'affected_pct': pct_outliers,
            'frames_lost': drop_frames_lost,
            'frames_lost_pct': drop_pct_lost,
            'max_frames': drop_max_frames,
            'gt_400_pct': drop_gt_400_pct
        })
        
        # Strategy: TRIM
        # We keep the sentence but cut it to 'limit'
        # Frames lost = (Actual - Limit) for outliers
        # Note: limit is float, cast to int
        trim_limits = limit.astype(int)
        # Only calculate loss where actual > limit
        trim_loss = (full_df['frames'] - trim_limits).clip(lower=0)
        trim_frames_lost = trim_loss.sum()
        trim_pct_lost = (trim_frames_lost / total_frames) * 100
        
        # Max frames after trim
        # Create a temporary series with trimmed values
        trimmed_frames = full_df['frames'].copy()
        # Use numpy where to apply limit
        trimmed_frames = np.where(is_outlier, trim_limits, trimmed_frames)
        trim_max_frames = trimmed_frames.max()
        
        # Count > 400 in trimmed
        trim_gt_400_count = (trimmed_frames > 400).sum()
        trim_gt_400_pct = (trim_gt_400_count / N) * 100
        
        print(f"{t:<10.1f} | {'TRIM':<8} | {num_outliers:<8} | {pct_outliers:<8.2f} | {trim_frames_lost:<12,.0f} | {trim_pct_lost:<8.2f} | {trim_max_frames:<10.0f} | {trim_gt_400_pct:<10.2f}")
        print("-" * 115)
        
        results.append({
            'threshold': t,
            'strategy': 'trim',
            'affected_count': num_outliers,
            'affected_pct': pct_outliers,
            'frames_lost': trim_frames_lost,
            'frames_lost_pct': trim_pct_lost,
            'max_frames': trim_max_frames,
            'gt_400_pct': trim_gt_400_pct
        })

    print("="*115)
    print("\n" + "="*60)
    print(f"SHORT OUTLIER ANALYSIS (Actual < Expected / Threshold)")
    print("="*60)
    print(f"{'Threshold':<10} | {'Strategy':<8} | {'Affected':<8} | {'% Data':<8} | {'Frames Lost':<12} | {'% Frames':<8}")
    print("-" * 80)
    
    for t in thresholds:
        # Short Limit = Expected / Threshold
        limit = full_df['expected_frames'] / t
        is_short = full_df['frames'] < limit
        num_short = is_short.sum()
        pct_short = (num_short / N) * 100
        
        # Strategy: DROP
        drop_frames_lost = full_df.loc[is_short, 'frames'].sum()
        drop_pct_lost = (drop_frames_lost / total_frames) * 100
        
        print(f"{t:<10.1f} | {'DROP':<8} | {num_short:<8} | {pct_short:<8.2f} | {drop_frames_lost:<12,.0f} | {drop_pct_lost:<8.2f}")

    print("="*115)
    print("\n" + "="*60)
    print(f"CHARACTER COUNT ANALYSIS (Frames < Characters)")
    print("="*60)
    
    full_df['char_count'] = full_df['sentence'].apply(lambda x: len(str(x)))
    is_too_fast = full_df['frames'] < full_df['char_count']
    num_too_fast = is_too_fast.sum()
    pct_too_fast = (num_too_fast / N) * 100
    
    print(f"Sentences where Frames < Characters: {num_too_fast} ({pct_too_fast:.2f}%)")
    
    if num_too_fast > 0:
        print("-" * 60)
        print("Top 10 'Too Fast' Examples:")
        print(f"{'Frames':<6} | {'Chars':<6} | {'Sentence'}")
        print("-" * 60)
        
        too_fast_df = full_df[is_too_fast].copy()
        too_fast_df['diff'] = too_fast_df['char_count'] - too_fast_df['frames']
        
        for _, row in too_fast_df.sort_values('diff', ascending=False).head(10).iterrows():
             sent = row['sentence']
             if len(sent) > 50: sent = sent[:47] + "..."
             print(f"{row['frames']:<6} | {row['char_count']:<6} | {sent}")

    print("="*115)
    print("\n" + "="*60)
    print(f"BPE TOKENIZER SIMULATION (Estimate: Tokens = Chars / 4)")
    print("="*60)
    
    # Heuristic: BPE compresses text by ~4x compared to characters
    full_df['est_tokens'] = (full_df['char_count'] / 4.0).astype(int).clip(lower=1)
    
    is_bpe_fast = full_df['frames'] < full_df['est_tokens']
    num_bpe_fast = is_bpe_fast.sum()
    pct_bpe_fast = (num_bpe_fast / N) * 100
    
    print(f"Sentences where Frames < Estimated Tokens: {num_bpe_fast} ({pct_bpe_fast:.2f}%)")
    
    if num_bpe_fast > 0:
        print("-" * 60)
        print("Top 10 'Too Fast' Examples (BPE):")
        print(f"{'Frames':<6} | {'Tokens':<6} | {'Sentence'}")
        print("-" * 60)
        
        bpe_fast_df = full_df[is_bpe_fast].copy()
        bpe_fast_df['diff'] = bpe_fast_df['est_tokens'] - bpe_fast_df['frames']
        
        for _, row in bpe_fast_df.sort_values('diff', ascending=False).head(10).iterrows():
             sent = row['sentence']
             if len(sent) > 50: sent = sent[:47] + "..."
             print(f"{row['frames']:<6} | {row['est_tokens']:<6} | {sent}")

    print("="*60)

if __name__ == "__main__":
    main()
