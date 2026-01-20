import argparse
import json
import logging
import pyarrow.parquet as pq
from pathlib import Path
from collections import Counter
from tokenizers import Tokenizer, models, pre_tokenizers
from tqdm import tqdm

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# --- CONFIG ---
# 1. Bump to 1000 to capture words like "CAT", "DOG", "COLOR"
TOP_K_GLOSSES = 200 # Back to 200 (Matches English Content Experiment) 

# 2. Corrected Synonym Map
SYNONYM_RULES = {
    "FEET": "FOOT",
    "TEETH": "TOOTH",
    "PERSON": "PEOPLE",  # PEOPLE (591) > PERSON (277)
    "THINGS": "THING",   # THING (321) > THINGS (189)
    "WAYS": "WAY",
    "TIMES": "TIME",     # "3 TIMES" -> "3 TIME" (Standard ASL)
    # REMOVED: "SOMETIMES" -> "TIME" (These are visually distinct signs)
    "PHONE": "TELEPHONE",
    "AUTO": "CAR",
    "AUTOMOBILE": "CAR",
    "BIKE": "BICYCLE",
    "DAD": "FATHER",
    "MOM": "MOTHER",
    "HI": "HELLO",       # Map HI -> HELLO or vice versa depending on your preference
    "OKAY": "OK",        # OK (198) > OKAY (177)
    "OK.": "OK",
    # REMOVED: "YES" -> "TRUE" (Distinct signs)
    # REMOVED: "NO" -> "NOT" (Distinct signs)
}

def normalize_gloss(g_str):
    # Standardize
    g_str = g_str.upper().strip()
    # Strip Punctuation but keep relevant markers if any
    g_str = g_str.strip(".,?!")
    
    # Apply Map
    if g_str in SYNONYM_RULES:
        return SYNONYM_RULES[g_str]
        
    return g_str

def create_normalized_vocab(data_root="data/processed_data", top_k=TOP_K_GLOSSES):
    data_path = Path(data_root)
    files = sorted(list(data_path.rglob("*.parquet")))
    logger.info(f"Found {len(files)} train shards.")
    
    raw_counter = Counter()
    normalized_counter = Counter()
    
    logger.info("Scanning dataset for Glosses...")
    for f in tqdm(files):
        try:
            # Read 'gloss' or 'GLOSS' depending on what your parquet has
            # Using read_pandas to be safe if pyarrow direct fails on case
            t = pq.read_table(f)
            col_name = 'GLOSS' if 'GLOSS' in t.column_names else 'gloss'
            
            if col_name in t.column_names:
                gloss_list = t[col_name].to_pylist()
                for g in gloss_list:
                    if not g: continue
                    
                    # Tokenize by space (WordLevel)
                    tokens = str(g).strip().split()
                    
                    for token in tokens:
                        raw_counter.update([token])
                        norm_token = normalize_gloss(token)
                        normalized_counter.update([norm_token])
        except Exception as e:
            logger.error(f"Error reading {f}: {e}")
            
    logger.info(f"Total Unique Raw Glosses: {len(raw_counter)}")
    logger.info(f"Total Unique Normalized Glosses: {len(normalized_counter)}")
    
    # Select Top K
    top_glosses_stats = normalized_counter.most_common(top_k)
    top_glosses = [w for w, c in top_glosses_stats]
    
    logger.info(f"Top 10 Normalized: {top_glosses[:10]}")
    logger.info(f"Cutoff Word #{top_k}: {top_glosses[-1]} ({normalized_counter[top_glosses[-1]]} occurrences)")
    
    # Create WordLevel Tokenizer (Deterministic IDs)
    # [PAD]=0, [UNK]=1, [BOS]=2, [EOS]=3
    vocab = {
        "[PAD]": 0,
        "[UNK]": 1,
        "[BOS]": 2,
        "[EOS]": 3
    }
    # Fill vocab starting at ID 4
    for i, word in enumerate(top_glosses):
        vocab[word] = i + 4
        
    tokenizer = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    
    # Save
    save_path = "tools/universal-ml/src/data/gloss_normalized_tokenizer.json"
    tokenizer.save(save_path)
    logger.info(f"✅ Saved tokenizer to {save_path}")
    
    # Save a human-readable vocab list for inspection
    with open("tools/universal-ml/src/data/gloss_vocab_list.txt", "w") as f:
        for w, c in top_glosses_stats:
            f.write(f"{w}\t{c}\n")

if __name__ == "__main__":
    create_normalized_vocab()