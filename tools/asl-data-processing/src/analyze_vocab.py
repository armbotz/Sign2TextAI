import argparse
import pandas as pd
import pyarrow.parquet as pq
from pathlib import Path
from tqdm import tqdm
import re
from collections import Counter

def load_data(path: Path):
    try:
        table = pq.read_table(path, columns=['length', 'sentence'])
        return table.to_pandas()
    except Exception as e:
        print(f"❌ Failed to read {path}: {e}")
        return pd.DataFrame()

def clean_text(text):
    # Simple normalization: lowercase, remove punctuation except apostrophes
    text = str(text).lower()
    text = re.sub(r"[^\w\s']", '', text)
    return text

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True, help="Directory containing processed shards")
    args = parser.parse_args()
    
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
    
    print("\n" + "="*60)
    print(f"WORD-LEVEL TOKENIZER ANALYSIS")
    print("="*60)
    
    # 1. Build Vocabulary
    print("Building Vocabulary...")
    word_counter = Counter()
    
    # We'll store token counts per sentence for the next step
    token_counts = []
    
    for text in tqdm(full_df['sentence'], desc="Tokenizing"):
        cleaned = clean_text(text)
        words = cleaned.split()
        word_counter.update(words)
        token_counts.append(len(words))
        
    vocab_size = len(word_counter)
    total_tokens = sum(word_counter.values())
    
    full_df['token_count'] = token_counts
    
    print(f"Total Sentences: {N:,}")
    print(f"Total Tokens:    {total_tokens:,}")
    print(f"Unique Words (Vocab Size): {vocab_size:,}")
    print("-" * 60)
    print("Top 20 Most Common Words:")
    for word, count in word_counter.most_common(20):
        print(f"{word:<15} : {count:,}")
    print("-" * 60)
    
    # 2. Feasibility Check (Frames < Tokens)
    # Word-level is the most compact representation (fewest tokens), 
    # so this is the "easiest" for CTC alignment, 
    # BUT the large vocab size makes the model head huge and hard to train.
    
    is_impossible = full_df['length'] < full_df['token_count']
    num_impossible = is_impossible.sum()
    pct_impossible = (num_impossible / N) * 100
    
    print(f"ALIGNMENT FEASIBILITY (Frames < Words)")
    print(f"Sentences where Frames < Word Count: {num_impossible} ({pct_impossible:.2f}%)")
    
    if num_impossible > 0:
        print("-" * 60)
        print("Top 10 'Impossible' Examples (Word Level):")
        print(f"{'Frames':<6} | {'Words':<6} | {'Sentence'}")
        print("-" * 60)
        
        impossible_df = full_df[is_impossible].copy()
        impossible_df['diff'] = impossible_df['token_count'] - impossible_df['length']
        
        for _, row in impossible_df.sort_values('diff', ascending=False).head(10).iterrows():
             sent = row['sentence']
             if len(sent) > 50: sent = sent[:47] + "..."
             print(f"{row['length']:<6} | {row['token_count']:<6} | {sent}")
             
    print("="*60)
    print("CONCLUSION:")
    if pct_impossible < 1.0:
        print("✅ Alignment is FEASIBLE with Word-Level Tokenizer.")
    else:
        print("❌ Alignment is DIFFICULT even with Word-Level Tokenizer.")
        
    if vocab_size > 10000:
        print(f"⚠️  Vocab Size ({vocab_size:,}) is LARGE. Training might be unstable or require huge data.")
    else:
        print(f"✅ Vocab Size ({vocab_size:,}) is manageable.")
        
    print("="*60)

if __name__ == "__main__":
    main()
