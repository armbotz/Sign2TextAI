import argparse
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import re

def normalize_text(text):
    """
    Lowercase and remove punctuation (except periods and apostrophes).
    """
    text = text.lower()
    # Remove everything that is not a word char, whitespace, period, or apostrophe
    text = re.sub(r"[^\w\s.']", '', text)
    return text

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True, help="Directory containing processed shards (e.g., data/processed_data)")
    parser.add_argument("--vocab_size", type=int, default=2000, help="Target vocabulary size")
    parser.add_argument("--out", default="tools/universal-ml/src/data/tokenizer.json", help="Output path for tokenizer")
    args = parser.parse_args()
    
    # 1. Load all text
    files = list(Path(args.dir).rglob("*.parquet"))
    print(f"Found {len(files)} shards in {args.dir}. Loading text...")
    
    sentences = []
    for f in tqdm(files, desc="Reading Shards"):
        try:
            df = pd.read_parquet(f, columns=['sentence'])
            # Normalize immediately
            batch = df['sentence'].astype(str).apply(normalize_text).tolist()
            sentences.extend(batch)
        except Exception as e:
            print(f"Error reading {f}: {e}")
            
    print(f"Total Sentences: {len(sentences):,}")
    
    # 2. Train Tokenizer
    print(f"Training BPE Tokenizer (Vocab Size: {args.vocab_size})...")
    
    tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    
    trainer = BpeTrainer(
        vocab_size=args.vocab_size, 
        special_tokens=["[PAD]", "[UNK]", "[BOS]", "[EOS]"],
        show_progress=True
    )
    
    tokenizer.train_from_iterator(sentences, trainer)
    
    # 3. Save
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(args.out)
    print(f"✅ Tokenizer saved to {args.out}")
    print(f"Actual Vocab Size: {tokenizer.get_vocab_size():,}")
    
    # 4. Test on a few examples
    print("-" * 60)
    print("Test Examples:")
    examples = sentences[:5]
    for text in examples:
        encoded = tokenizer.encode(text)
        print(f"Text:   {text[:50]}...")
        print(f"Tokens: {encoded.tokens}")
        print(f"IDs:    {encoded.ids}")
        print(f"Count:  {len(encoded.ids)}")
        print("-" * 60)

if __name__ == "__main__":
    main()
