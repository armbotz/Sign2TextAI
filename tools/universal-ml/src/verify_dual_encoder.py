import torch
import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.models.architectures.shift_gcn import get_dual_adjacency_matrices
from src.models.architectures.asl_translator import ASLTranslator

def verify():
    print("running Verification...")
    
    # 1. Check Matrices
    A_body, A_hands = get_dual_adjacency_matrices()
    print(f"A_body Shape: {A_body.shape} (Expected 44,44)")
    print(f"A_hands Shape: {A_hands.shape} (Expected 42,42)")
    
    # 2. Instantiate Model
    print("\nInitializing ASLTranslator(multi_encoder=True)...")
    model = ASLTranslator(
        num_classes=100, 
        input_dim=602, 
        hidden_dim=256, 
        multi_encoder=True,
        dropout=0.1
    )
    
    # 3. Dummy Forward
    B, T = 2, 50
    x = torch.randn(B, T, 86, 7)
    
    print(f"\nForward Pass input: {x.shape}")
    out = model(x, return_features=True)
    print(f"Output shape: {out.shape}")
    
    if out.shape == (B, T, 256):
        print("✅ SUCCESS: Output shape matches expected (B, T, 256)")
    else:
        print(f"❌ FAIL: Output shape mismatch {out.shape}")

    # 4. Check Seq2Seq Compatibility
    print("\nChecking 'output_format' behavior...")
    model_seq2seq = ASLTranslator(
        num_classes=100,
        multi_encoder=True,
        output_format='features'
    )
    out_default = model_seq2seq(x) # Should default to features
    if out_default.shape == (B, T, 256):
        print("✅ SUCCESS: Default output is features when output_format='features'")
    else:
        print(f"❌ FAIL: Default output mismatch {out_default.shape}")

if __name__ == "__main__":
    verify()
