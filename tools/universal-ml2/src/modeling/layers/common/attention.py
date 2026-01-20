import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class MultiHeadSelfAttention(nn.Module):
    """
    Standard MHSA with optional Relative Positional Encoding support.
    """
    def __init__(self, d_model, num_heads, dropout=0.1, use_relative_pe=False, max_len=5000):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        
        assert self.head_dim * num_heads == d_model, "d_model must be divisible by num_heads"
        
        self.query = nn.Linear(d_model, d_model)
        self.key = nn.Linear(d_model, d_model)
        self.value = nn.Linear(d_model, d_model)
        
        self.out = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(self.head_dim)
        
        self.use_relative_pe = use_relative_pe
        if use_relative_pe:
            # Shaw et al. or Transformer-XL style table
            # We use a simple learnable Embedding for relative positions
            # Range: [-max_len, max_len]
            self.max_len = max_len
            self.rel_embeddings = nn.Embedding(2 * max_len + 1, self.head_dim)

    def _get_relative_embeddings(self, L):
        # Create relative index matrix
        # (L, L)
        range_vec = torch.arange(L)
        # distance[i, j] = i - j
        distance_mat = range_vec.unsqueeze(1) - range_vec.unsqueeze(0) 
        # Clip to max_len
        distance_mat_clipped = torch.clamp(distance_mat, -self.max_len, self.max_len)
        # Shift to [0, 2*max_len]
        final_mat = distance_mat_clipped + self.max_len
        return self.rel_embeddings(final_mat.to(self.rel_embeddings.weight.device))

    def forward(self, x, mask=None):
        """
        x: (Batch, Time, Dim)
        mask: (Batch, Time) or (Batch, 1, Time, Time)
        """
        B, T, D = x.shape
        
        # (B, T, H, head_dim) -> (B, H, T, head_dim)
        q = self.query(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.key(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.value(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Content-Content score: (B, H, T, T)
        content_score = torch.matmul(q, k.transpose(-2, -1))
        
        if self.use_relative_pe:
            # Relative Positional Score
            # R: (T, T, head_dim)
            R = self._get_relative_embeddings(T) 
            # q: (B, H, T, head_dim). R: (T, T, head_dim)
            # We want Q * R^T logic.
            # q varies by Batch and Head. R is shared.
            # (B, H, T, 1, head_dim) * (1, 1, 1, T, head_dim) -> optimized logic?
            # Standard efficient implementation:
            # (T, B*H, head_dim) -> Einstein Summation
            # q_reshaped: (B, H, T, head_dim)
            # bias: (B, H, T, T) computed from q and R
            
            # Simple unoptimized:
            # (B, H, T, 1, head_dim) * (1, 1, T, T, head_dim) is heavy.
            # Instead: q * R.transpose(-1, -2)?? No R is (T, T, D).
            # We calculate "AC" or "BD" term. Here just Q*R_rel.
            
            # Let's use `einsum` for clarity: 'b h i d, j i d -> b h i j'
            # i=target_pos, j=source_pos.
            # R(i, j) is embedding for dist i-j.
            # relative_score: (B, H, T, T)
            relative_score = torch.einsum('b h i d, i j d -> b h i j', q, R)
            
            scores = (content_score + relative_score) / self.scale
        else:
            scores = content_score / self.scale
        
        if mask is not None:
             scores = scores.masked_fill(mask == 0, -1e9)
             
        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        
        context = torch.matmul(attn, v)
        context = context.transpose(1, 2).contiguous().view(B, T, D)
        
        return self.out(context)
