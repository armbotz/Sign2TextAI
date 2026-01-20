import torch
import torch.nn as nn
from src.modeling.builder import build_model
import pytest

def test_builder_dry_run_stgcn_conformer():
    """Verify builder can construct STGCN -> Conformer chain with auto dims."""
    
    config = {
        "model": {
            "type": "sequential", 
            # Sequential wrapper type or just list? 
            # Builder usually expects list of layers if type is sequential?
            # Or root config has 'layers' list.
            "layers": [
                # 1. STGCN: Explicit dims first
                {
                    "type": "stgcn",
                    "in_channels": 10,
                    "out_channels": 64,
                    "kernel_size": 9,
                    "graph_layout": "mediapipe86"
                },
                # 2. Conformer: Implicit dim (auto)
                {
                    "type": "conformer",
                    "d_model": "auto", # Should resolve to 64
                    "num_heads": 4
                },
                 # 3. Linear (Atomic): Implicit dim
                {
                     "type": "linear",
                     "in_features": "auto", # Should resolve to 64
                     "out_features": 10
                }
            ]
        }
    }
    
    # Input: (B, C, T, V) -> (1, 10, 50, 86)
    # Note: Conformer expects (B, T, C). STGCN outputs (N, C, T, V).
    # We need a PERMUTE/VIEW layer in between usually!
    # Update config to include Permute/Flatten.
    
    config_fixed = {
        "model": {
            "type": "sequential",
            "layers": [
                {
                    "type": "stgcn",
                    "in_channels": 10,
                    "out_channels": 64,
                    "kernel_size": 9,
                    "graph_layout": "mediapipe86"
                },
                # Flatten V into C? Or Select V?
                # Conformer usually takes sequence of vectors.
                # STGCN output is (N, C, T, V).
                # If we average V (Pooling)? Or Flatten C*V?
                # Let's pool V: (N, C, T, 1) -> (N, C, T).
                # Or just View.
                # Let's add View/Permute to verification.
                {
                     "type": "permute",
                     "dims": [0, 2, 3, 1] # (N, T, V, C)
                },
                {
                     "type": "view",
                     "shape": [-1, 50, 86*64] # (N, T, V*C) - Wait, T=50 is fixed?
                     # Builder dry run should handle dynamic shapes if -1 is used.
                     # But view requires explicit ints usually if not -1.
                     # Let's use Flatten(2) -> Flatten V and C?
                     # (N, T, V, C) flatten 2,3 -> (N, T, V*C)
                },
                {
                    "type": "flatten",
                    "start_dim": 2
                },
                # Now (N, T, C_new)
                {
                    "type": "conformer",
                    "d_model": "auto", # Should match 86*64
                    "num_heads": 4
                },
                # Regressor
                # (N, T, C) -> Mean pool? Or Last token?
                # Let's just project last dimension
                {
                    "type": "linear",
                    "in_features": "auto",
                    "out_features": 10
                }
            ]
        }
    }
    
    dummy_input = torch.randn(1, 10, 50, 86)
    
    model = build_model(config_fixed["model"], dummy_input)
    
    assert isinstance(model, nn.Module)
    
    # Check forward
    out = model(dummy_input)
    assert "out" in out
    # Shape: (1, 50, 10)
    assert out["out"].shape == (1, 50, 10)
