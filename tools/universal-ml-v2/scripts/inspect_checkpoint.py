import torch
import sys

def inspect(path):
    print(f"Loading {path}...")
    try:
        ckpt = torch.load(path, map_location="cpu")
        state_dict = ckpt['state_dict'] if 'state_dict' in ckpt else ckpt
        print(f"Total keys: {len(state_dict)}")
        print("First 20 keys:")
        for i, k in enumerate(state_dict.keys()):
            if i >= 20: break
            print(f"  {k}")
            
        print("\nSearching for 'encoder' keys:")
        enc_keys = [k for k in state_dict.keys() if "encoder" in k]
        print(f"Found {len(enc_keys)} keys with 'encoder'.")
        if enc_keys:
            print("First 5:")
            for k in enc_keys[:5]:
                print(f"  {k}")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    if len(sys.argv) > 1:
        inspect(sys.argv[1])
    else:
        print("Usage: python inspect_checkpoint.py <path>")
