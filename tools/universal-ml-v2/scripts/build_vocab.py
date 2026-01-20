import sys
import os
import argparse
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from src.data.preprocessing import TokenizerWrapper

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data_path", help="Path to parquet file(s)")
    parser.add_argument("output_path", help="Path to save tokenizer.json")
    parser.add_argument("--vocab_size", type=int, default=1000)
    args = parser.parse_args()
    
    tokenizer = TokenizerWrapper(vocab_size=args.vocab_size)
    tokenizer.fit_on_parquet(args.data_path)
    
    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
    tokenizer.save(args.output_path)
    print(f"Tokenizer saved to {args.output_path}")

if __name__ == "__main__":
    main()
