import torch
from src.modeling.layers.common.embeddings import STGCNEmbedding

def test_stgcn_embedding_init_aliases():
    # Case 1: in_channels
    layer1 = STGCNEmbedding(in_channels=128, hidden_dim=64)
    assert layer1.conv.in_channels == 128
    
    # Case 2: input_dim (Builder style)
    layer2 = STGCNEmbedding(input_dim=256, hidden_dim=64)
    assert layer2.conv.in_channels == 256
    
    # Check forward shape (N, T, D) -> (N, C, V, T)
    # If D is treated as V*C or just C with V=1?
    # The implementation does unsqueeze(1) -> (N, 1, V, C) then permute -> (N, C, V, T)?
    # Wait, implementation says:
    # if x.ndim == 3: x = x.unsqueeze(1) # (N, 1, V, C) 
    # This implies x was (N, V, C).
    # If x is (N, T, D), then T is usually dim 1.
    # If input is (N, T, D), this logic assumes (N, V, C) -> T=1 ??
    # We should verify forward pass behavior too.
    
    batch_size = 2
    T = 10
    D = 256
    x = torch.randn(batch_size, T, D)
    
    # Implementation:
    # (N, T, D) -> (N, D, 1, T)
    # conv(D, hidden) -> (N, Hidden, 1, T)
    
    out = layer2(x)
    assert out.shape[1] == 64 # Hidden dim
    assert out.shape[2] == 1  # V=1
    assert out.shape[3] == T  # T=10
