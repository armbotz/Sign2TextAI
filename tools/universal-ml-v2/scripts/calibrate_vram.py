import os
import sys
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
import argparse
from tqdm import tqdm
import math
import gc

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from src.core.config_parser import ConfigParser
from src.modeling.builder import build_model
from src.engine.task_adapter import TaskAdapter
import src.modeling.layers.blocks # Register Blocks

def get_total_vram_mb():
    if not torch.cuda.is_available():
        return 0
    props = torch.cuda.get_device_properties(0)
    return props.total_memory / (1024 ** 2)

def estimate_max_tokens(config_path, max_seq_len=1000, start_tokens=5000, step_tokens=5000, safety_margin_gb=1.0):
    print(f"--- VRAM Calibration Tool ---")
    print(f"Config: {config_path}")
    
    # 1. Load Config & Model
    config = ConfigParser.load(config_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    if device.type == "cpu":
        print("Error: CUDA not available. Cannot calibrate VRAM.")
        return
        
    print("Building Model...")
    # Dummy input for builder
    dummy_input = torch.randn(1, 100, 1147) # Shape doesn't strictly matter for builder structure usually, but good to be close
    model = build_model(config["model"], dummy_input)
    model = model.to(device)
    model.train()
    
    optimizer = optim.AdamW(model.parameters(), lr=1e-3)
    scaler = None
    use_amp = config["training"].get("amp", False)
    use_bf16 = False
    if use_amp:
        if torch.cuda.is_bf16_supported():
             use_bf16 = True
             print("AMP: BFloat16")
        else:
             from torch.cuda.amp import GradScaler
             scaler = GradScaler()
             print("AMP: Float16 (GradScaler)")

    total_vram = get_total_vram_mb()
    print(f"Total VRAM: {total_vram:.2f} MB")
    
    # Task Adapter for Loss
    task = TaskAdapter(config["task"])
    if hasattr(task, "loss_fn"): task.loss_fn = task.loss_fn.to(device)

    # 1.5 Scan Dataset for Max Length
    print("Scanning dataset for max sequence length...")
    try:
        from src.data.io import ParquetDataset
        train_pattern = config["data"]["train_pattern"]
        # Use cache=True to leverage existing cache from training
        # Pass split="train" to find the SAME cache file as training
        ds = ParquetDataset(glob_pattern=train_pattern, feature_columns=[], cache=True, split="train")
        lengths = ds.get_column("length")
        if lengths:
            max_len_found = max(lengths)
            print(f"Max sequence length found in dataset: {max_len_found}")
            # Add small buffer for safety?
            max_seq_len = max_len_found
        else:
            print("Warning: Could not retrieve lengths. Using default 1000.")
    except Exception as e:
        print(f"Warning: Failed to scan dataset ({e}). Using default 1000.")

    # 2. Binary Search Validation
    # We want to find the highest token count that DOESN'T OOM.
    # But binary search is tricky with OOM because OOM might fragment memory.
    # Safer: Linear scan or "Double then Binary"?
    # Let's try: Increase by step until OOM, then binary search the last interval?
    # Or just simple Step Increase is robust enough if we reset?
    # Actually, recovery from OOM in same process is hard. PyTorch allocator might be in bad state.
    # Ideally we run this in subprocesses. But that's complex.
    # We will try `try...except RuntimeError` + `gc.collect()`. It usually works for simple cases.

    curr_tokens = start_tokens
    max_safe_tokens = 0
    oom_reached = False
    
    print(f"Calibrating with Sequence Length: {max_seq_len}...")
    
    while not oom_reached:
        # Construct Batch
        # tokens = B * L
        batch_size = max(1, curr_tokens // max_seq_len)
        actual_tokens = batch_size * max_seq_len
        
        print(f"Testing: {actual_tokens} tokens (B={batch_size}, L={max_seq_len})...", end="", flush=True)
        
        try:
            # 1. Clear Cache
            torch.cuda.empty_cache()
            optimizer.zero_grad(set_to_none=True)
            
            # 2. Fake Data
            # Input: (B, T, C)
            inputs = torch.randn(batch_size, max_seq_len, 1147, device=device)
            if use_bf16: inputs = inputs.to(torch.bfloat16)
            
            # Target
            # CTC: (B, S) - assume S is smaller, say T/4
            target_len = max(1, max_seq_len // 4)
            targets = torch.randint(1, 100, (batch_size, target_len), device=device)
            
            # 3. Forward + Backward
            from torch.cuda.amp import autocast
            with autocast(dtype=torch.bfloat16 if use_bf16 else torch.float16, enabled=use_amp):
                 # Task Input
                 model_inputs = {"x": inputs}
                 # If model is EncoderDecoder, we need 'tgt'.
                 # Mock 'tgt' for calibration
                 target_len = max(1, max_seq_len // 4)
                 
                 # Check if model accepts 'tgt'
                 # But model is dynamic.
                 # Task Adapter constructs inputs? 
                 # We are bypassing task input construction here and manually feeding 'inputs'.
                 # Let's fix this: Use TaskAdapter to build inputs from mock batch.
                 
                 batch_mock = {"token_ids": targets, "lengths": torch.full((batch_size,), max_seq_len), "target_lengths": torch.full((batch_size,), target_len)}
                 # We need to put 'inputs' (x) into batch_mock?
                 # No, task.batch_to_model_inputs extracts FROM batch.
                 # So we put 'keypoints' (x) into batch_mock.
                 batch_mock["keypoints"] = inputs
                 
                 # Now use task to get model_inputs
                 model_inputs = task.batch_to_model_inputs(batch_mock)
                 
                 # Forward (Unpack dict)
                 outputs = model(**model_inputs)
                 
                 # Loss
                 # Mock batch for task
                 batch_mock = {"token_ids": targets, "lengths": torch.full((batch_size,), max_seq_len), "target_lengths": torch.full((batch_size,), target_len)}
                 loss_dict = task.compute_loss(outputs, batch_mock)
                 loss = loss_dict["loss"]
            
            if scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()
                
            print(f" PASS. VRAM: {torch.cuda.memory_reserved(0)/1024**2:.0f}MB")
            
            max_safe_tokens = actual_tokens
            curr_tokens += step_tokens
            
            # Optimization: If we are close to Total VRAM, slow down step?
            # Nah, linear scan is fine.
            
        except RuntimeError as e:
            if "out of memory" in str(e):
                print(f" OOM!")
                oom_reached = True
                torch.cuda.empty_cache()
            else:
                print(f" Error: {e}")
                oom_reached = True # Stop on other errors too
                
    # 3. Apply Safety Margin
    # User wanted "Subtract 1GB".
    # Since we can't easily map 1GB to tokens dynamically (constant weights vs dynamic activations), 
    # we'll approximate.
    # 1GB is ~8% of 12GB.
    # Let's be conservative. The logic "Max Fit - 1GB" implies we want total usage to be Max - 1GB.
    # We found `max_safe_tokens` which is the highest step that PASSED.
    # But the NEXT step failed. So the limit is between max_safe and max_safe+step.
    # Let's take `max_safe_tokens` as the "Absolute physical limit found".
    # Reducing it to be safe.
    
    # Heuristic: Reduce by 10% or just subtract fixed amount?
    # Simple percentage is robust. 0.9.
    # Or, if user really wants "Unused Buffer", we check how much memory was used at `max_safe_tokens`.
    # But `memory_reserved` might be inaccurate due to caching.
    
    # Let's apply a 15% safety buffer.
    recommended_tokens = int(max_safe_tokens * 0.85)
    print(f"\n--- Results ---")
    print(f"Max Crash Tokens (approx): {curr_tokens}")
    print(f"Max Stable Tokens: {max_safe_tokens}")
    print(f"Recommended Tokens (with buffer): {recommended_tokens}")
    
    return recommended_tokens

def update_config(config_path, new_tokens):
    import re
    with open(config_path, "r") as f:
        content = f.read()
    
    # Regex to find max_vram_tokens: ...
    # Match digits OR "Auto" OR quoted strings
    pattern = r"(max_vram_tokens:\s*)([\"']?\w+[\"']?)"
    
    # Check if exists
    if re.search(pattern, content):
        new_content = re.sub(pattern, f"\\g<1>{new_tokens}", content)
        with open(config_path, "w") as f:
            f.write(new_content)
        print(f"Updated {config_path} with max_vram_tokens: {new_tokens}")
    else:
        print("Warning: Could not find 'max_vram_tokens' in yaml to update.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config", help="Path to config yaml")
    args = parser.parse_args()
    
    tokens = estimate_max_tokens(args.config)
    
    if tokens:
        update_config(args.config, tokens)
