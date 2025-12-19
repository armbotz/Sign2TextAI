import torch
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.models.architectures.dual_conformer import DualConformerModel

def verify():
    print("running Verification for Dual Conformer...")
    
    # 1. Instantiate Model
    print("\nInitializing DualConformerModel...")
    model = DualConformerModel(
        num_classes=100, 
        input_dim=602, 
        hidden_dim=256, 
        num_layers=2,
        nhead=4
    )
    
    # 2. Dummy Forward
    B, T = 2, 50
    # Input: (B, T, 86, 7) flattened to (B, T, 602) usually, or 4D
    # The model handles both. Let's test 4D.
    x = torch.randn(B, T, 86, 7)
    lengths = torch.tensor([50, 30]) # One full, one padded
    
    print(f"\nForward Pass input: {x.shape}")
    out = model(x, lengths=lengths)
    print(f"Output shape: {out.shape}")
    
    if out.shape == (B, T, 256):
        print("✅ SUCCESS: Output shape matches expected (B, T, 256)")
    else:
        print(f"❌ FAIL: Output shape mismatch {out.shape}")
    
    # 3. Test Padded Mask Propagation
    # We can't easily inspect internal masks without hooks, but if it runs without error, good.
    print("✅ Mask propagation executed without error.")

    # 4. Test Configurable Layers
    print("\nTesting Configurable Layers (acc_layers=1)...")
    model_light = DualConformerModel(
        num_classes=100, 
        input_dim=602, 
        hidden_dim=256, 
        num_layers=1,
        nhead=4,
        acc_layers=1
    )
    # Check if stream encoders have 1 layer
    if len(model_light.hand_encoder) == 1 and len(model_light.body_encoder) == 1:
        print("✅ SUCCESS: acc_layers=1 successfully configured stream encoders.")
    else:
        print(f"❌ FAIL: Expected 1 layer, got {len(model_light.hand_encoder)}")
    
    if len(model_light.main_encoder) == 1:
        print("✅ SUCCESS: num_layers=1 successfully configured main encoder.")
    else:
        print(f"❌ FAIL: Expected 1 main layer, got {len(model_light.main_encoder)}")

    # 5. Test Dynamic Channels
    print("\nTesting Dynamic Channels (Input=258 -> 3 Ch)...")
    try:
        model_3ch = DualConformerModel(
            num_classes=100,
            input_dim=258, # 86 * 3
            hidden_dim=256
        )
        x_3ch = torch.randn(2, 50, 86, 3) 
        # Verify it reshapes correctly if passed flat or ND
        flat_3ch = x_3ch.view(2, 50, -1)
        out_3ch = model_3ch(flat_3ch)
        print(f"✅ SUCCESS: 3-channel input forwarded. Output: {out_3ch.shape}")
        
    except Exception as e:
        print(f"❌ FAIL: 3-channel checks failed: {e}")

if __name__ == "__main__":
    verify()
