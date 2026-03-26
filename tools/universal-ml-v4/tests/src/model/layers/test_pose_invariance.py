import torch
import numpy as np
import pytest

from src.model.layers.blocks import PoseInvarianceBlock

def test_pose_invariance_geometric_correctness():
    # Setup: 2 samples, 10 frames, 86 nodes, 7 channels
    B, T, V, C = 2, 10, 86, 7
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Create synthetic "signer"
    # Shoulders at index 0 and 1
    # Frame 0: perfectly horizontal, width 2.0, centered at (10, 10)
    x = torch.zeros((B, T, V, C), device=device)
    
    # Define a simple skeleton with shoulders and some other points
    l_shoulder_idx = 0
    r_shoulder_idx = 1
    other_idx = 5 # Wrist
    
    # Initial state (unnormalized)
    # Signs are at (10, 10), width 2.0, horizontal
    x[:, :, l_shoulder_idx, 0] = 9.0
    x[:, :, l_shoulder_idx, 1] = 10.0
    x[:, :, r_shoulder_idx, 0] = 11.0
    x[:, :, r_shoulder_idx, 1] = 10.0
    x[:, :, other_idx, 0] = 10.0
    x[:, :, other_idx, 1] = 12.0 # Point above neck
    
    # Apply a known perturbation to Sample 1: Rotate by 45 degrees and scale by 2.0
    angle = np.pi / 4.0 # 45 degrees
    cos, sin = np.cos(angle), np.sin(angle)
    
    # Points relative to (10, 10)
    # L: (-1, 0) -> R(-1, 0) * 2 = (-1.414, -1.414)
    # R: (1, 0)  -> R(1, 0) * 2  = (1.414, 1.414)
    # O: (0, 2)  -> R(0, 2) * 2  = (-2.828, 2.828)
    
    # Sample 1 gets rotated and offset more
    offset = torch.tensor([50.0, 50.0], device=device)
    
    for b in range(B):
        for t in range(T):
            if b == 1:
                # Perturb sample 1
                # L
                x[b, t, l_shoulder_idx, 0] = offset[0] + 2.0 * (-1.0 * cos - 0.0 * sin)
                x[b, t, l_shoulder_idx, 1] = offset[1] + 2.0 * (-1.0 * sin + 0.0 * cos)
                # R
                x[b, t, r_shoulder_idx, 0] = offset[0] + 2.0 * (1.0 * cos - 0.0 * sin)
                x[b, t, r_shoulder_idx, 1] = offset[1] + 2.0 * (1.0 * sin + 0.0 * cos)
                # O
                x[b, t, other_idx, 0] = offset[0] + 2.0 * (0.0 * cos - 2.0 * sin) # Note: the y in original was 2 relative to neck
                x[b, t, other_idx, 1] = offset[1] + 2.0 * (0.0 * sin + 2.0 * cos)
            else:
                # Sample 0 just has a simple offset
                x[b, t, :, :2] += torch.tensor([10.0, 10.0], device=device)

    # Initialize Block
    config = {
        "l_shoulder_idx": l_shoulder_idx,
        "r_shoulder_idx": r_shoulder_idx,
        "scale_target": 1.0,
        "robust_scaling": True
    }
    block = PoseInvarianceBlock(config).to(device)
    
    # Forward Pass
    out = block(x)
    
    # --- Assertions ---
    
    # 1. Centering: Neck should be at (0, 0)
    neck_out = (out[:, :, l_shoulder_idx, :2] + out[:, :, r_shoulder_idx, :2]) / 2.0
    torch.testing.assert_close(neck_out, torch.zeros_like(neck_out), atol=1e-5, rtol=1e-5)
    
    # 2. Orientation: Shoulders should be horizontal (y_diff = 0, x_diff > 0)
    l_sh_out = out[:, :, l_shoulder_idx, :2]
    r_sh_out = out[:, :, r_shoulder_idx, :2]
    
    # y coordinates should be equal (horizontal)
    torch.testing.assert_close(l_sh_out[..., 1], r_sh_out[..., 1], atol=1e-5, rtol=1e-5)
    # Right shoulder should be to the right of left shoulder
    assert torch.all(r_sh_out[..., 0] > l_sh_out[..., 0])
    
    # 3. Scaling: Shoulder width should be exactly scale_target (1.0)
    width_out = torch.norm(r_sh_out - l_sh_out, dim=-1)
    torch.testing.assert_close(width_out, torch.ones_like(width_out) * 1.0, atol=1e-5, rtol=1e-5)
    
    # 4. Relative Topology: Distance from neck to 'other' point should be invariant (scaled by width ratio)
    # Original width was 2.0 (Sample 0) and 4.0 (Sample 1). Target width is 1.0.
    # Original distance neck-to-other was 2.0.
    # Target distance neck-to-other should be 2.0 / (original_width / target_width) = 2.0 / (width / 1.0)
    # Sample 0: neck(0,0), other(0, 2) -> width 2.0. Scaled by 0.5 -> neck(0,0), other(0, 1).
    # Sample 1: neck(0,0), other(0, -4) ->... wait, I did dy calculation differently.
    
    dist_neck_other = torch.norm(out[:, :, other_idx, :2], dim=-1)
    # For Sample 0 (orig width 2, target 1): 2.0 * 0.5 = 1.0
    # For Sample 1 (orig width 4, target 1): 4.0 * 0.25 = 1.0
    torch.testing.assert_close(dist_neck_other, torch.ones_like(dist_neck_other) * 1.0, atol=1e-5, rtol=1e-5)

    print("PoseInvarianceBlock geometric test passed!")

if __name__ == "__main__":
    test_pose_invariance_geometric_correctness()
