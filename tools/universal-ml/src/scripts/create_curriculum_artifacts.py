
import pyarrow.parquet as pq
from pathlib import Path
from collections import Counter
import json
import glob
from tqdm import tqdm
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.trainers import WordLevelTrainer
from tokenizers.pre_tokenizers import Whitespace

def create_artifacts(data_root="data/processed_data", output_dir="tools/universal-ml/src/data", N=100):
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    all_files = sorted(glob.glob(f"{data_root}/*.parquet"))
    
    train_files = [f for f in all_files if "train_" in Path(f).name]
    val_files = [f for f in all_files if "val_" in Path(f).name]
    
    # 1. Compute Vocab from Train
    print("Computing Vocab from Train...")
    train_gloss_counts = Counter()
    
    # Keep track of valid indices {filename: [indices]}
    whitelist = {}
    
    # Validation Whitelist (using Train Vocab)
    
    # Temporary storage to avoid re-reading for whitelist generation if memory permits, 
    # but for safety let's do two passes or store minimal info.
    # Actually, we can just do one pass if we store everything, but dataset is huge?
    # No, we need counts first to define Top-N. So two passes (or one pass to build counts + store tokens in RAM).
    # 32k videos * avg 10 tokens = 320k tokens strings. RAM is fine.
    
    dataset_data = {} # filename -> list of gloss tokens
    
    # Scan Train
    for f in tqdm(train_files, desc="Scanning Train"):
        try:
            t = pq.read_table(f, columns=['gloss'])
            glosses = t['gloss'].to_pylist()
            
            file_data = []
            for g in glosses:
                if g is None: 
                    file_data.append(None)
                    continue
                g_str = str(g).strip()
                tokens = g_str.split()
                train_gloss_counts.update(tokens)
                file_data.append(tokens)
            
            dataset_data[Path(f).name] = file_data
            
        except Exception as e:
            print(f"Error reading {f}: {e}")

    # Scan Val
    for f in tqdm(val_files, desc="Scanning Val"):
        try:
            t = pq.read_table(f, columns=['gloss'])
            glosses = t['gloss'].to_pylist()
            file_data = []
            for g in glosses:
                if g is None:
                    file_data.append(None)
                    continue
                file_data.append(str(g).strip().split())
            dataset_data[Path(f).name] = file_data
        except Exception as e:
            print(f"Error {f}")

    # Define Top-N
    top_n_list = [word for word, count in train_gloss_counts.most_common(N)]
    top_n_set = set(top_n_list)
    print(f"Top-{N} Vocab selected. Examples: {top_n_list[:10]}")
    
    # 2. Train Tokenizer
    print("Training Tokenizer...")
    tokenizer = Tokenizer(WordLevel(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    
    trainer = WordLevelTrainer(
        vocab_size=N + 10, # Add buffer for specials
        min_frequency=1,   # We are strictly forcing top N
        special_tokens=["[PAD]", "[UNK]", "[BOS]", "[EOS]"],
        show_progress=True
    )
    
    # Train on the Top-N list itself (simulated corpus)
    # This ensures exact vocab match
    tokenizer.train_from_iterator(top_n_list, trainer=trainer)
    
    tokenizer_path = Path(output_dir) / f"gloss_curriculum_top{N}_tokenizer.json"
    tokenizer.save(str(tokenizer_path))
    print(f"Saved Tokenizer to {tokenizer_path}")
    
    # 3. Generate Whitelist
    print("Generating Whitelist...")
    total_samples = 0
    
    for filename, video_list in dataset_data.items():
        valid_indices = []
        for idx, tokens in enumerate(video_list):
            if not tokens: continue
            
            if set(tokens).issubset(top_n_set):
                valid_indices.append(idx)
        
        if valid_indices:
            whitelist[filename] = valid_indices
            total_samples += len(valid_indices)
            
    print(f"Whitelist generated with {total_samples} samples across {len(whitelist)} files.")
    
    whitelist_path = Path(output_dir) / f"whitelist_top{N}.json"
    with open(whitelist_path, 'w') as f:
        json.dump(whitelist, f, indent=2)
    print(f"Saved Whitelist to {whitelist_path}")

if __name__ == "__main__":
    create_artifacts()
