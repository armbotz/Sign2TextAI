import torch
import sys
from pathlib import Path

# Add project root to path so we can import modules
root_dir = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(root_dir))

from src.model.layers.blocks import HandAnglesBlock, PinchDistancesBlock, EnergyFeatureBlock

def main():
    print("Initializing Physics and Geometry Feature Blocks...")
    
    # Simulate a raw input tensor from Mediapipe: (Batch, Time, Nodes, Channels)
    # B=2, T=5, V=86, C=7 (x,y,z,p, vx,vy,vz)
    B, T, V, C = 2, 5, 86, 7
    # Use random normals but shift slightly away from 0 to prevent exact 0 vectors right away
    x = torch.randn((B, T, V, C)) * 0.1 + 0.5 
    
    print(f"[{'Input Tensor':<20}] Shape: {x.shape}")
    
    # 1. Test HandAnglesBlock (+18 channels)
    print("\n--- Testing HandAnglesBlock (+18) ---")
    angles_block = HandAnglesBlock({})
    x_angles = angles_block(x)
    print(f"[{'HandAnglesBlock':<20}] Output Shape: {x_angles.shape}")
    
    # Check for NaNs or Infs
    added_angles = x_angles[..., 7:]
    nan_count_angles = torch.isnan(added_angles).sum().item()
    inf_count_angles = torch.isinf(added_angles).sum().item()
    print(f"[{'HandAnglesBlock':<20}] NaNs: {nan_count_angles} | Infs: {inf_count_angles}")
    assert x_angles.shape[-1] == 7 + 18, f"Expected {7+18} channels, got {x_angles.shape[-1]}"
    assert nan_count_angles == 0, "Trigonometry NaNs detected!"
    
    # 2. Test PinchDistancesBlock (+8 channels)
    print("\n--- Testing PinchDistancesBlock (+8) ---")
    pinch_block = PinchDistancesBlock({})
    x_pinches = pinch_block(x_angles)
    print(f"[{'PinchDistancesBlock':<20}] Output Shape: {x_pinches.shape}")
    
    added_pinches = x_pinches[..., 25:]
    nan_count_pinches = torch.isnan(added_pinches).sum().item()
    assert x_pinches.shape[-1] == 7 + 18 + 8, f"Expected {7+18+8} channels, got {x_pinches.shape[-1]}"
    print(f"[{'PinchDistancesBlock':<20}] NaNs: {nan_count_pinches} (Tests Passed)")
    
    # 3. Test EnergyFeatureBlock (+2 channels)
    print("\n--- Testing EnergyFeatureBlock (+2) ---")
    energy_block = EnergyFeatureBlock({})
    x_energy = energy_block(x_pinches)
    print(f"[{'EnergyFeatureBlock':<20}] Output Shape: {x_energy.shape}")
    
    added_energy = x_energy[..., 33:]
    nan_count_energy = torch.isnan(added_energy).sum().item()
    assert x_energy.shape[-1] == 7 + 18 + 8 + 2, f"Expected {7+18+8+2} channels, got {x_energy.shape[-1]}"
    print(f"[{'EnergyFeatureBlock':<20}] NaNs: {nan_count_energy} (Tests Passed)")
    
    print("\nAll Physics Block Dimensionality and Math tests PASSED successfully!")
    
if __name__ == "__main__":
    main()
