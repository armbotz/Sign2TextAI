import pytest
import torch
import torch.nn as nn
import os
import sys

# Ensure src in path
sys.path.append(os.path.join(os.path.dirname(__file__), '../../src'))
from src.modeling.meta_arch import GraphMetaModel

# Dummy layers for testing
class AddOne(nn.Module):
    def forward(self, x):
        return x + 1

class ConcatTwo(nn.Module):
    def forward(self, inputs):
        # inputs is list
        return torch.cat(inputs, dim=-1)

def test_meta_model_dag():
    """Test directed acyclic graph execution."""
    # Define a simple topology:
    # 1. Start (Input) -> A
    # 2. A -> B
    # 3. A -> C
    # 4. [B, C] -> D (Concat)
    
    # We mock the layer list/config.
    # GraphMetaModel usually takes a ModuleList and a config_list.
    
    layers = nn.ModuleList([
        AddOne(),     # A (idx 0)
        AddOne(),     # B (idx 1)
        AddOne(),     # C (idx 2)
        ConcatTwo()   # D (idx 3)
    ])
    
    # Config describing flow
    # Assuming standard config structure: {name: "A", inputs: ["input_name"]}
    layer_configs = [
        {"name": "A", "inputs": ["x"]}, # Input key 'x'
        {"name": "B", "inputs": ["A"]},
        {"name": "C", "inputs": ["A"]},
        {"name": "D", "inputs": ["B", "C"]}
    ]
    
    model = GraphMetaModel(layers, layer_configs)
    
    # Input dictionary
    x = torch.ones(1, 1) # val 1
    state = {"x": x}
    
    out = model(state)
    
    # Check intermediate values
    # A = 1 + 1 = 2
    # B = 2 + 1 = 3
    # C = 2 + 1 = 3
    # D = Concat(3, 3) -> [3, 3] (size 2)
    
    # GraphMetaModel returns the final output "out"? Or the whole dict?
    # Usually the whole dict or specific key. Let's assume it returns dict or result of last layer?
    # Master plan says "returns dict".
    
    assert torch.allclose(out["A"], torch.tensor([[2.0]]))
    assert torch.allclose(out["B"], torch.tensor([[3.0]]))
    assert torch.allclose(out["C"], torch.tensor([[3.0]]))
    assert torch.allclose(out["D"], torch.tensor([[3.0, 3.0]]))
