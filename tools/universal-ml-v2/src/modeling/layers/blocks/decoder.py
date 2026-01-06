import torch
import torch.nn as nn
from src.core.registry import register

@register("transformer_decoder")
class TransformerDecoderBlock(nn.Module):
    """
    Standard Transformer Decoder Wrapper.
    """
    def __init__(self, d_model, num_heads, num_layers=2, dim_feedforward=1024, dropout=0.1):
        super().__init__()
        
        layer = nn.TransformerDecoderLayer(
            d_model=d_model, 
            nhead=num_heads, 
            dim_feedforward=dim_feedforward, 
            dropout=dropout,
            batch_first=True
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers=num_layers)
        self.d_model = d_model
        
    def forward(self, tgt, memory, tgt_mask=None, memory_mask=None, tgt_key_padding_mask=None, memory_key_padding_mask=None):
        """
        tgt: (B, T_tgt, C) - Decoder Input (Shifted Targets)
        memory: (B, T_src, C) - Encoder Output
        tgt_mask: (T_tgt, T_tgt) - Causal Mask usually
        """
        if tgt_mask is None:
            # Auto-generate causal mask if missing?
            # Usually better to generate it outside or here if T changes.
            T = tgt.shape[1]
            tgt_mask = nn.Transformer.generate_square_subsequent_mask(T).to(tgt.device)
            
        out = self.decoder(
            tgt, 
            memory, 
            tgt_mask=tgt_mask, 
            memory_mask=memory_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=memory_key_padding_mask
        )
        return out
