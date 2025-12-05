import argparse
import pandas as pd
import numpy as np
import pyarrow.parquet as pq
from pathlib import Path
from tqdm import tqdm
import glob

def check_data(path: Path):
    try:
        table = pq.read_table(path, columns=['length', 'sentence', 'video_id'])
        df = table.to_pandas()
        return df
    except Exception as e:
        print(f"❌ Failed to read {path}: {e}")
        return pd.DataFrame()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True, help="Directory containing processed shards")
    parser.add_argument("--csv", help="Path to original labels CSV for cross-reference")
    parser.add_argument("--threshold", type=float, default=3.0, help="Outlier threshold multiplier (default: 3.0)")
    args = parser.parse_args()
    
    files = list(Path(args.dir).rglob("*.parquet"))
    print(f"Found {len(files)} shards. Computing semantic statistics...")
    
    all_data = []
    
    for p in tqdm(files, desc="Scanning Shards"):
        df = check_data(p)
        if not df.empty:
            all_data.append(df)
            
    if not all_data:
        print("No data found!")
        return
        
    full_df = pd.concat(all_data, ignore_index=True)
    N = len(full_df)
    
    # Calculate Word Counts
    full_df['word_count'] = full_df['sentence'].apply(lambda x: len(str(x).split()))
    full_df['frames'] = full_df['length']
    
    # Filter out empty sentences if any
    full_df = full_df[full_df['word_count'] > 0]
    
    # Calculate Frames Per Word (FPW)
    full_df['fpw'] = full_df['frames'] / full_df['word_count']
    
    # Global Stats
    total_frames = full_df['frames'].sum()
    total_words = full_df['word_count'].sum()
    global_avg_fpw = total_frames / total_words
    
    print("\n" + "="*60)
    print(f"SEMANTIC LENGTH STATISTICS")
    print("="*60)
    print(f"Total Sentences: {N:,}")
    print(f"Total Words:     {total_words:,}")
    print(f"Avg Frames/Word: {global_avg_fpw:.2f} (Global)")
    print(f"Avg Frames/Word: {full_df['fpw'].mean():.2f} (Per Sentence Mean)")
    print("-" * 60)
    
    # Outlier Detection
    # Rule: Frames > Threshold * (WordCount * GlobalAvgFPW)
    full_df['expected_frames'] = full_df['word_count'] * global_avg_fpw
    full_df['is_outlier'] = full_df['frames'] > (args.threshold * full_df['expected_frames'])
    
    outliers = full_df[full_df['is_outlier']].copy()
    num_outliers = len(outliers)
    pct_outliers = (num_outliers / N) * 100
    
    print(f"OUTLIER ANALYSIS (Threshold: > {args.threshold}x Expected Length)")
    print(f"Outliers Found:  {num_outliers} ({pct_outliers:.2f}%)")
    print("-" * 60)
    
    # Cross-Reference with CSV if provided
    if args.csv and num_outliers > 0:
        print(f"Loading CSV from {args.csv}...")
        try:
            csv_df = pd.read_csv(args.csv, sep='\t')
            # Ensure VIDEO_ID is string
            csv_df['VIDEO_ID'] = csv_df['VIDEO_ID'].astype(str)
            
            # Rename for merge
            outliers['VIDEO_ID'] = outliers['video_id'].astype(str)
            outliers['SENTENCE'] = outliers['sentence'].astype(str)
            
            merged = pd.merge(outliers, csv_df, on=['VIDEO_ID', 'SENTENCE'], how='left')
            
            print("\nCROSS-REFERENCE REPORT (Labeling vs Processing)")
            # Path construction helper
            # Assuming standard How2Sign structure: ../../data/How2Sign/train_raw_videos/raw_videos/{VIDEO_ID}.mp4
            # We'll just print the absolute path if we can guess it, or relative.
            # Let's try to construct a likely path.
            
            print(f"{'Ratio':<6} | {'Start (s)':<9} | {'Dur (s)':<7} | {'Path (Guess)'}")
            print("-" * 120)
            
            for _, row in merged.sort_values('fpw', ascending=False).head(20).iterrows():
                if pd.isna(row['START_REALIGNED']):
                    continue
                    
                start_time = row['START_REALIGNED']
                duration = row['END_REALIGNED'] - row['START_REALIGNED']
                ratio = row['frames'] / (row['word_count'] * global_avg_fpw)
                
                # Construct Path
                video_filename = f"{row['VIDEO_ID']}.mp4"
                # Try to find it relative to CSV location if possible, or just print filename
                # User asked for full path if possible. 
                # We know the structure: data/How2Sign/train_raw_videos/raw_videos/
                # Let's assume the CSV is in data/How2Sign/train_raw_videos/
                
                csv_dir = Path(args.csv).parent
                video_path = csv_dir / "raw_videos" / video_filename
                video_path_str = str(video_path.resolve())
                
                print(f"{ratio:.1f}x  | {start_time:<9.2f} | {duration:<7.2f} | {video_path_str}")
                print(f"   Sentence: {row['sentence']}")
                print("-" * 120)
                
        except Exception as e:
            print(f"Failed to load/merge CSV: {e}")
            import traceback
            traceback.print_exc()
            
    elif num_outliers > 0:
        print("Top 10 Outliers (Slowest / Most Frames):")
        outliers['ratio'] = outliers['frames'] / outliers['expected_frames']
        top_outliers = outliers.sort_values('ratio', ascending=False).head(10)
        
        print(f"{'Ratio':<6} | {'Frames':<6} | {'Words':<5} | {'Sentence'}")
        print("-" * 60)
        for _, row in top_outliers.iterrows():
            sent = row['sentence']
            if len(sent) > 50: sent = sent[:47] + "..."
            print(f"{row['ratio']:.1f}x  | {row['frames']:<6} | {row['word_count']:<5} | {sent}")
            
    print("="*60)

if __name__ == "__main__":
    main()
