import os
import json
import pandas as pd
from pathlib import Path

def main():
    root_dir = Path("G:/PythonProjects/_for_classes/Sign2TextAI/data")
    
    # Paths
    asl_citizen_vocab_path = root_dir / "training_ready/asl_citizen_arrow/gloss_vocab.json"
    h2s_train_csv = root_dir / "How2Sign/train_raw_videos/how2sign_gloss_train.csv"
    h2s_val_csv = root_dir / "How2Sign/val_raw_videos/how2sign_gloss_val.csv"
    
    out_vocab_path = root_dir / "training_ready/union_gloss_vocab.json"
    
    print("--- Phase 15: Building Union Vocabulary ---")
    
    # 1. Load the Base ASL Citizen Vocab
    if not asl_citizen_vocab_path.exists():
        print(f"Error: Base ASL Citizen Vocab not found at {asl_citizen_vocab_path}")
        return
        
    with open(asl_citizen_vocab_path, "r", encoding="utf-8") as f:
        base_vocab = json.load(f)
        
    print(f"Loaded {len(base_vocab)} ASL Citizen glosses.")
    
    union_vocab = base_vocab.copy()
    current_index = max(union_vocab.values()) + 1
    
    # 2. Extract unique How2Sign Glosses
    novel_h2s_glosses = set()
    
    for csv_path in [h2s_train_csv, h2s_val_csv]:
        if not csv_path.exists():
            print(f"Error: How2Sign CSV missing at {csv_path}")
            return
            
        print(f"Scanning {csv_path.name}...")
        df = pd.read_csv(csv_path)
        
        for _, row in df.iterrows():
            raw_gloss = row['GLOSS']
            
            # THE FIX: Catch pandas NaNs before they become "nan" strings
            if pd.isna(raw_gloss):
                continue
                
            gloss_sequence = str(raw_gloss).strip()
            words = gloss_sequence.split()
            
            for w in words:
                word_clean = w.strip().upper()
                if word_clean and word_clean not in union_vocab:
                    novel_h2s_glosses.add(word_clean)
                    
    print(f"Discovered {len(novel_h2s_glosses)} completely novel How2Sign glosses.")
    
    # 3. Append to Union Vocab
    novel_sorted = sorted(list(novel_h2s_glosses))
    for word in novel_sorted:
        union_vocab[word] = current_index
        current_index += 1
        
    # 4. Insert Special Tokens (<unk> and <blank>)
    unk_token = "<unk>"
    union_vocab[unk_token] = current_index
    current_index += 1
    
    blank_token = "<blank>"
    union_vocab[blank_token] = current_index
    
    total_size = len(union_vocab)
    print(f"\nFinal Union Vocabulary Size: {total_size}")
    print(f"  - <unk>   index: {union_vocab['<unk>']}")
    print(f"  - <blank> index: {union_vocab['<blank>']}")
    
    # 5. Save to disk
    out_vocab_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_vocab_path, "w", encoding="utf-8") as f:
        json.dump(union_vocab, f, indent=4)
        
    print(f"Successfully saved to: {out_vocab_path.absolute()}")

if __name__ == "__main__":
    main()