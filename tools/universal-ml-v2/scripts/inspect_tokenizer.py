import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from src.data.preprocessing import TokenizerWrapper
import torch

def main():
    path = "experiments/vocab/tokenizer.json"
    print(f"Loading {path}...")
    tokenizer = TokenizerWrapper()
    tokenizer.load(path)
    
    text = "hello world"
    ids = tokenizer.encode(text)
    print(f"Text: '{text}'")
    print(f"IDs: {ids}")
    decoded = tokenizer.decode(ids)
    print(f"Decoded: '{decoded}'")
    
    print("\nVocab Inspection:")
    vocab = tokenizer.tokenizer.get_vocab()
    # Sort by ID
    sorted_vocab = sorted(vocab.items(), key=lambda x: x[1])
    for token, id in sorted_vocab[:20]: # First 20
        print(f"{id}: '{token}'")
        
    print("...")
    
    # Check what '}' maps to
    if '}' in vocab:
        print(f"}} ID: {vocab['}']}")
        
    # Check what maps to '}'
    print("\nReverse Lookup for special chars:")
    for token, id in sorted_vocab:
        if "}" in token:
            print(f"{id}: '{token}'")

if __name__ == "__main__":
    main()
