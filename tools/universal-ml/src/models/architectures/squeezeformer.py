import torch
import torch.nn as nn

class SqueezeFormerBlock(nn.Module):
    """
    SqueezeFormer Block: Temporal Encoder.
    Downsamples time -> Transformer -> Upsamples time.
    """
    def __init__(self, input_dim, hidden_dim, num_heads=4, dropout=0.1):
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        
        # 1. Downsample (Conv1d)
        # CHANGED: Stride 1 (was 2) to fix Time Budget for 10 FPS data.
        self.downsample = nn.Conv1d(input_dim, hidden_dim, kernel_size=3, stride=1, padding=1)
        
        # 2. Transformer Encoder Layer
        # batch_first=True is important
        self.attention = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim)
        )
        self.norm2 = nn.LayerNorm(hidden_dim)
        
        # 3. Upsample (Transposed Conv1d)
        # CHANGED: Stride 1 (was 2) to match downsample.
        self.upsample = nn.ConvTranspose1d(hidden_dim, input_dim, kernel_size=3, stride=1, padding=1)
        
        self.act = nn.SiLU()

    def forward(self, x, key_padding_mask=None):
        # x: (N, T, C)
        # key_padding_mask: (N, T) boolean mask (True = ignored)
        
        # --- Downsample ---
        # Permute to (N, C, T) for Conv1d
        x_in = x.permute(0, 2, 1)
        x_down = self.downsample(x_in) # (N, H, T) - Stride 1 now
        x_down = self.act(x_down)
        
        # --- Transformer ---
        # Permute back to (N, T, H)
        x_trans = x_down.permute(0, 2, 1)
        
        # Downsample mask if provided
        if key_padding_mask is not None:
            # Mask is (N, T).
            # Since Stride is 1, we don't need to slice.
            mask_down = key_padding_mask
            # Handle mismatch due to padding (safety)
            if mask_down.shape[1] != x_trans.shape[1]:
                mask_down = mask_down[:, :x_trans.shape[1]]
        else:
            mask_down = None
            
        # Self-Attention
        # key_padding_mask: If True, value is ignored.
        attn_out, _ = self.attention(x_trans, x_trans, x_trans, key_padding_mask=mask_down)
        x_trans = self.norm1(x_trans + attn_out)
        
        ffn_out = self.ffn(x_trans)
        x_trans = self.norm2(x_trans + ffn_out)
        
        # --- Upsample ---
        # Permute to (N, H, T/2)
        x_up_in = x_trans.permute(0, 2, 1)
        x_up = self.upsample(x_up_in) # (N, C, T)
        
        # Residual Connection (if shapes match exactly, otherwise interpolation needed)
        # x_in is (N, C, T). x_up is (N, C, T).
        # Due to stride/padding, T might differ by 1.
        if x_up.size(2) != x_in.size(2):
            x_up = torch.nn.functional.interpolate(x_up, size=x_in.size(2), mode='linear', align_corners=False)
            
        x_out = x_in + x_up # Residual
        
        return x_out.permute(0, 2, 1) # (N, T, C)
