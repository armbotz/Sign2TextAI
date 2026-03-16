import os
import torch
import torch.nn as nn
from pathlib import Path

def main():
    print("--- Phase 15: PyTorch Weight Grafting ---")
    root_dir = Path("G:/PythonProjects/_for_classes/Sign2TextAI/tools/universal-ml-v4")
    
    ckpt_path = root_dir / "experiments/2026-02-27/asl_signnet_v12_v002/checkpoints/best_val_Accuracy.ckpt"
    out_ckpt_path = root_dir / "experiments/2026-02-27/asl_signnet_v12_v002/checkpoints/v12_union_vocab_init.ckpt"
    
    # 1. Load the fully trained V12 model
    if not ckpt_path.exists():
        print(f"Error: Original checkpoint not found at {ckpt_path}")
        return
        
    print(f"Loading checkpoint: {ckpt_path.name}")
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    state_dict = checkpoint["state_dict"]
    
    # Target sizes
    old_vocab_size = 2731
    new_vocab_size = 18245 # 2731 ASL + 15512 H2S + 1 unk + 1 blank
    in_features = 256
    
    modified_keys = []
    
    # 2. Iterate and surgically graft targeted matrices
    for key, tensor in list(state_dict.items()):
        
        # Look for the absolute final linear classifier block's weight
        if tensor.shape == (old_vocab_size, in_features):
            print(f"-> [GRAFTING TARGET FOUND] Weight Tensor: {key}")
            
            # Generate a new randomized dummy layer exactly following PyTorch defaults
            dummy_layer = nn.Linear(in_features, new_vocab_size)
            new_weight = dummy_layer.weight.data.clone()
            
            # Extract Pre-Trained Math
            old_weights = tensor.clone()
            
            # SPLICE: Replace the first 2731 bounds with our 80% confident mathematics
            new_weight[:old_vocab_size, :] = old_weights
            
            # Replace dictionary entry
            state_dict[key] = new_weight
            modified_keys.append(key)
            
        # Look for the absolute final linear classifier block's bias
        elif tensor.shape == (old_vocab_size,):
            print(f"-> [GRAFTING TARGET FOUND] Bias Tensor: {key}")
            
            dummy_layer = nn.Linear(in_features, new_vocab_size)
            new_bias = dummy_layer.bias.data.clone()
            
            old_biases = tensor.clone()
            
            # SPLICE
            new_bias[:old_vocab_size] = old_biases
            
            state_dict[key] = new_bias
            modified_keys.append(key)
            
    if len(modified_keys) == 0:
        print("Error: Could not find tensors matching the old vocab shape (2731).")
        return
        
    # 3. Securely override and save the PyTorch dictionary mappings
    checkpoint["state_dict"] = state_dict
    
    # It's important we clear optimizer states since we structurally changed a layer,
    # so PyTorch/Adam doesn't crash from sizing mismatches on its momentum arrays.
    checkpoint["optimizer_states"] = []
    checkpoint["lr_schedulers"] = []
    
    torch.save(checkpoint, out_ckpt_path)
    
    print("\n[SUCCESS] Surgery Complete.")
    print(f"Tensors grafted: {', '.join(modified_keys)}")
    print(f"New Checkpoint generated: {out_ckpt_path.absolute()}")

if __name__ == "__main__":
    main()
