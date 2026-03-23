import unittest
import torch
import torch.nn as nn
import sys
from pathlib import Path

# Add project root to path so we can import modules
root_dir = Path(__file__).resolve().parent.parent.parent.parent.parent
sys.path.append(str(root_dir))

from src.model.layers.blocks import CTRGCNBlock, MSTCNBlock

class TestAdvancedBlocks(unittest.TestCase):
    def setUp(self):
        self.B = 2
        self.T = 16
        self.V = 21
        self.C_in = 32
        self.C_out = 64

    def test_ctrgcn_block(self):
        """Test Channel-Wise Topology Refinement Graph Convolution."""
        config = {
            "in_dim": self.C_in,
            "out_dim": self.C_out,
            "num_nodes": self.V,
            "dropout": 0.1
        }
        
        block = CTRGCNBlock(config)
        # Input tensor: (B, T, V, C)
        x = torch.randn(self.B, self.T, self.V, self.C_in)
        
        try:
            out = block(x)
        except Exception as e:
            self.fail(f"CTRGCNBlock forward pass raised Exception: {e}")
            
        self.assertEqual(out.shape, (self.B, self.T, self.V, self.C_out), 
                         f"CTRGCNBlock shape mismatch. Expected {(self.B, self.T, self.V, self.C_out)}, got {out.shape}")
                         
        self.assertEqual(torch.isnan(out).sum().item(), 0, "CTRGCNBlock produced NaNs!")
        self.assertEqual(torch.isinf(out).sum().item(), 0, "CTRGCNBlock produced Infs!")

    def test_mstcn_block(self):
        """Test Multi-Scale Temporal Convolutional Network."""
        config = {
            "in_dim": self.C_in,
            "out_dim": self.C_out,
            "dilations": [1, 2, 4],
            "dropout": 0.1
        }
        
        block = MSTCNBlock(config)
        # Input tensor: (B, T, C)
        x = torch.randn(self.B, self.T, self.C_in)
        
        try:
            out = block(x)
        except Exception as e:
            self.fail(f"MSTCNBlock forward pass raised Exception: {e}")
            
        self.assertEqual(out.shape, (self.B, self.T, self.C_out), 
                         f"MSTCNBlock shape mismatch. Expected {(self.B, self.T, self.C_out)}, got {out.shape}")
                         
        self.assertEqual(torch.isnan(out).sum().item(), 0, "MSTCNBlock produced NaNs!")
        self.assertEqual(torch.isinf(out).sum().item(), 0, "MSTCNBlock produced Infs!")

if __name__ == '__main__':
    unittest.main()
