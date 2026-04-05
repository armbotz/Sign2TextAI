import json
import csv
import argparse
from pathlib import Path
from typing import List, Set

def load_vocab(vocab_path: str) -> Set[str]:
    """Load ASL Citizen glosses and return as a set of uppercase strings."""
    with open(vocab_path, "r", encoding="utf-8") as f:
        vocab = json.load(f)
    return {g.upper() for g in vocab.keys()}

def validate_line(glosses_str: str, english_str: str, vocab: Set[str]) -> List[str]:
    """Check for missing glosses in a single sentence."""
    glosses = [g.strip().upper() for g in glosses_str.split() if g.strip()]
    missing = [g for g in glosses if g not in vocab]
    return missing

def main():
    parser = argparse.ArgumentParser(description="Validate synthetic ASL data against vocabulary.")
    parser.add_argument("--csv", type=str, required=True, help="Path to the synthetic data CSV (delimited by |)")
    parser.add_argument("--vocab", type=str, default="../universal-ml-v4/data/training_ready/asl_citizen_arrow/gloss_vocab.json", help="Path to gloss_vocab.json")
    parser.add_argument("--output", type=str, default="validated_data.csv", help="Clean output CSV path")
    args = parser.parse_args()

    vocab = load_vocab(args.vocab)
    print(f"Loaded {len(vocab)} glosses from vocabulary.")

    valid_count = 0
    total_count = 0
    all_missing_glosses = set()

    with open(args.csv, "r", encoding="utf-8") as f_in, \
         open(args.output, "w", encoding="utf-8", newline="") as f_out:
        
        reader = csv.reader(f_in, delimiter="|")
        writer = csv.writer(f_out, delimiter="|")
        
        # Header (if exists)
        header = next(reader)
        writer.writerow(header)

        for row in reader:
            if len(row) < 2:
                continue
            
            total_count += 1
            gloss_seq, english = row[0], row[1]
            missing = validate_line(gloss_seq, english, vocab)
            
            if not missing:
                writer.writerow(row)
                valid_count += 1
            else:
                for m in missing:
                    all_missing_glosses.add(m)

    print(f"Validation complete: {valid_count}/{total_count} sentences are valid.")
    if all_missing_glosses:
        print(f"FAILED: Found {len(all_missing_glosses)} glosses not in vocabulary:")
        print(sorted(list(all_missing_glosses)))
    else:
        print("SUCCESS: All glosses verified against ASL Citizen vocabulary.")

if __name__ == "__main__":
    main()
