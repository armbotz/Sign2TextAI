import argparse
import json
import logging
import polars as pl
from pathlib import Path
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, processors, normalizers
from collections import Counter

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Standard "English Function Words" that likely don't map to ASL signs directly
STOPWORDS = {
    "a", "an", "the", "is", "are", "am", "was", "were", "be", "being", "been",
    "to", "of", "and", "or", "but", "in", "on", "at", "by", "for", "with", 
    "as", "it", "this", "that", "these", "those", "have", "has", "had",
    "do", "does", "did", "my", "your", "his", "her", "its", "our", "their",
    "from", "up", "down", "out", "so", "if", "then", "just", "very"
}

def analyze_and_create_tokenizer(data_root, top_k=200):
    data_path = Path(data_root)
    # Recursively find processed train shards
    files = list(data_path.rglob("train_data_*.parquet"))
    logger.info(f"Found {len(files)} processed train shards.")
    
    word_counter = Counter()
    
    logger.info("Scanning dataset for English content...")
    for f in files:
        if "test" in f.name: continue # Skip test
        
        df = pl.read_parquet(f, columns=["sentence"])
        texts = df["sentence"].to_list()
        
        for text in texts:
            if not text: continue
            # Normalize: Lowercase, strip punctuation roughly
            # We simply split by space and strip non-alpha
            words = text.lower().split()
            valid_words = []
            for w in words:
                clean_w = ''.join(filter(str.isalpha, w))
                if clean_w and clean_w not in STOPWORDS and len(clean_w) > 1:
                    valid_words.append(clean_w) # Keep lowercase as asl.py lowercases input
            
            word_counter.update(valid_words)
            
    logger.info(f"Total unique content words found: {len(word_counter)}")
    
    # Select Top K
    top_words = [w for w, c in word_counter.most_common(top_k)]
    logger.info(f"Top {top_k} Content Words: {top_words[:20]}...")
    
    # Create Tokenizer
    tokenizer = Tokenizer(models.WordLevel(vocab={
        "[PAD]": 0,
        "[UNK]": 1,
        "[BOS]": 2,
        "[EOS]": 3,
        **{word: i+4 for i, word in enumerate(top_words)}
    }, unk_token="[UNK]"))
    
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    
    save_path = Path("tools/universal-ml/src/data/english_content_tokenizer.json")
    tokenizer.save(str(save_path))
    logger.info(f"Saved tokenizer to {save_path}")
    
    # Save Stopwords for ASLDataset to use?
    # Actually, we rely on the tokenizer doing the filtering?
    # If we map everything else to UNK, and then filter UNKs?
    # Better: Save the vocab list so we know what is "valid".
    
    # BUT user insisted on "not include any of the common words that do not appear in asl".
    # If we just map "the" to [UNK], and filter [UNK], we achieve it.
    
if __name__ == "__main__":
    analyze_and_create_tokenizer("data")
