import torch
import pyarrow as pa
from src.model.layers.blocks import PoseInvarianceBlock
from src.data.adapters.runtime import RuntimeDataAdapter
import numpy as np
import os

def analyze_dataset_stats(arrow_path):
    print(f"Analyzing {arrow_path} for scale outliers...")
    table = pa.ipc.open_file(arrow_path).read_all()
    
    widths = []
    outliers = []
    
    for i in range(len(table)):
        kp_bytes = table.column("keypoints")[i].as_buffer()
        shape = table.column("shape")[i].as_py()
        kp = np.frombuffer(kp_bytes, dtype=np.float32).reshape(shape)
        
        # Shoulders are at index 0, 1 in 86-point layout
        l_sh = kp[:, 0, :2]
        r_sh = kp[:, 1, :2]
        # Distance per frame
        w = np.linalg.norm(r_sh - l_sh, axis=-1)
        
        # Mask zeros like our block does
        valid_w = w[w > 1e-4] # Use 1e-4 as a practical 'is-detected' threshold
        if valid_w.size > 0:
            med_w = np.median(valid_w)
            widths.append(med_w)
            # A natural width is ~0.4. If it's < 0.05, it's likely an outlier.
            if med_w < 0.05:
                outliers.append((i, med_w))
        
    print(f"Dataset Shoulder Widths:")
    print(f"  Mean:   {np.mean(widths):.4f}")
    print(f"  Std:    {np.std(widths):.4f}")
    print(f"  Min:    {np.min(widths):.4f}")
    print(f"  Max:    {np.max(widths):.4f}")
    print(f"  Found {len(outliers)} outliers (width < 0.05)")
    if outliers:
        print(f"  First 5 outliers: {outliers[:5]}")
    return np.mean(widths)

def test_block_output_range():
    # Setup block with current config
    config = {
        "l_shoulder_idx": 0,
        "r_shoulder_idx": 1,
        "scale_target": 1.0,
        "robust_scaling": True
    }
    block = PoseInvarianceBlock(config)
    
    # Create a "normal" signer (shoulders at 0.4 and 0.6 in 0-1 scale)
    # Width = 0.2
    B, T, V, C = 4, 30, 86, 7
    x = torch.zeros((B, T, V, C))
    x[:, :, 0, :2] = torch.tensor([0.4, 0.4])
    x[:, :, 1, :2] = torch.tensor([0.6, 0.4])
    x[:, :, 5, :2] = torch.tensor([0.5, 0.8]) # Center point below
    
    out = block(x)
    
    print("\nScaling Test (Target=1.0, Width=0.2):")
    print(f"  Input shoulders: (0.4, 0.4), (0.6, 0.4) -> width 0.2")
    print(f"  Output width:    {torch.norm(out[0, 0, 1, :2] - out[0, 0, 0, :2]):.4f}")
    print(f"  Output Min/Max:  {out.min().item():.4f} / {out.max().item():.4f}")
    
    # Repeat with target 0.2
    block.scale_target = 0.2
    out = block(x)
    print("\nScaling Test (Target=0.2, Width=0.2):")
    print(f"  Output width:    {torch.norm(out[0, 0, 1, :2] - out[0, 0, 0, :2]):.4f}")
    print(f"  Output Min/Max:  {out.min().item():.4f} / {out.max().item():.4f}")

    # Test Padding Bug
    # 64 frames, only 20 are "real", 44 are padding (zeros)
    x_padded = torch.zeros((1, 64, 86, 7))
    x_padded[:, :20, 0, :2] = torch.tensor([0.4, 0.4])
    x_padded[:, :20, 1, :2] = torch.tensor([0.6, 0.4])
    
    # Block with target 0.45
    block.scale_target = 0.45
    out_padded = block(x_padded)
    
    print("\nPadding Test (20 real, 44 zeros, target 0.45):")
    # Calculate median width in the block's internal logic style
    w_internal = torch.norm(x_padded[:, :, 1, :2] - x_padded[:, :, 0, :2], dim=-1) # (1, 64)
    med_val, _ = torch.median(w_internal, dim=1)
    print(f"  Raw Median Width (including zeros): {med_val.item():.6f}")
    print(f"  Scale Factor used: {0.45 / max(1e-6, med_val.item()):.1f}")
    print(f"  Output Max Value (should be ~0.5, but if bug exists it will be huge): {out_padded.max().item():.1f}")

if __name__ == "__main__":
    # Point to the NEW 7-channel reprocessed arrows
    PATH = "G:/PythonProjects/_for_classes/Sign2TextAI/data/training_ready/asl_citizen_7ch/asl_citizen_val.arrow"
    if not os.path.exists(PATH):
        PATH = "G:/PythonProjects/_for_classes/Sign2TextAI/data/training_ready/asl_citizen_arrow/asl_citizen_val.arrow"
    
    try:
        avg_w = analyze_dataset_stats(PATH)
    except Exception as e:
        print(f"Could not analyze dataset: {e}")
    
    test_block_output_range()
