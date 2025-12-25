import argparse
from tokenizers import Tokenizer, decoders
from tokenizers.models import BPE, WordLevel
from tokenizers.trainers import BpeTrainer, WordLevelTrainer
from tokenizers.pre_tokenizers import Whitespace
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import re

def normalize_text(text, is_gloss=False):
    """
    Normalize text based on content type.
    English (default): Lowercase, remove punctuation (except periods and apostrophes).
    Gloss: Preserve case, preserve dashes, remove other special chars if needed.
    """
    if is_gloss:
        # Gloss mode: Preserve Case (usually upper), Preserve Dashes
        # Start by stripping basic whitespace
        text = text.strip()
        # We generally want to keep letters, numbers, and dashes.
        # Maybe spaces too.
        # Glosses like "G-BOOK" should stay "G-BOOK".
        # Glosses might have weird chars? 
        # For now, let's just ensure it's clean but keep the structure.
        return text
    else:
        # English Mode (Legacy)
        text = text.lower()
        
        # specific replacements for fractions/weird chars if known
        text = text.replace("½", "1/2").replace("¾", "3/4")
        
        # Remove everything that is not a word char, whitespace, period, or apostrophe
        # \w includes numbers and underscores. We want to be strict? 
        # Actually \w is fine (a-z0-9_). 
        # But let's explicitly strip accented chars by encoding/decoding or strict regex
        import unicodedata
        text = unicodedata.normalize('NFKD', text).encode('ascii', 'ignore').decode('utf-8')
        
        text = re.sub(r"[^\w\s.']", '', text)
        return text

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True, help="Directory containing processed shards (e.g., data/processed_data)")
    parser.add_argument("--vocab_size", type=int, default=2000, help="Target vocabulary size")
    parser.add_argument("--out", default="tools/universal-ml/src/data/tokenizer.json", help="Output path for tokenizer")
    parser.add_argument("--column", default="sentence", help="Column to read from parquet (sentence/gloss)")
    parser.add_argument("--gloss", action="store_true", help="Enable Gloss mode (Case-sensitive, preserve dashes)")
    args = parser.parse_args()
    
    # 1. Load all text
    files = list(Path(args.dir).rglob("*.parquet"))
    print(f"Found {len(files)} shards in {args.dir}. Loading text from column '{args.column}'...")
    
    sentences = []
    for f in tqdm(files, desc="Reading Shards"):
        try:
            df = pd.read_parquet(f, columns=[args.column])
            # Normalize immediately
            # Filter out None/NaN
            raw_texts = df[args.column].dropna().astype(str).tolist()
            
            batch = [normalize_text(t, is_gloss=args.gloss) for t in raw_texts]
            sentences.extend(batch)
        except Exception as e:
            # It's possible some older parquets don't have the column if we added it recently?
            # Or just broken file.
            print(f"Error reading {f}: {e}")
            
    print(f"Total Lines: {len(sentences):,}")
    
    # 2. Train Tokenizer
    print(f"Training Tokenizer (Vocab Size: {args.vocab_size}, Gloss Mode: {args.gloss})...")
    
    if args.gloss:
        # Gloss Mode: WordLevel
        print("Using WordLevel Model (Preserving compound glosses like 'GIVE-UP')")
        tokenizer = Tokenizer(WordLevel(unk_token="[UNK]"))
        tokenizer.pre_tokenizer = Whitespace()
        
        trainer = WordLevelTrainer(
            vocab_size=args.vocab_size,
            min_frequency=2, # User requested min freq 2
            special_tokens=["[PAD]", "[UNK]", "[BOS]", "[EOS]"],
            show_progress=True
        )
    else:
        # Default: BPE
        print("Using BPE Model (English Subwords)")
        tokenizer = Tokenizer(BPE(unk_token="[UNK]", end_of_word_suffix="</w>"))
        tokenizer.pre_tokenizer = Whitespace()
        tokenizer.decoder = decoders.BPEDecoder(suffix="</w>")
        
        trainer = BpeTrainer(
            vocab_size=args.vocab_size, 
            min_frequency=2,
            special_tokens=["[PAD]", "[UNK]", "[BOS]", "[EOS]"],
            end_of_word_suffix="</w>",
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
