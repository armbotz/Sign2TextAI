import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from src.modeling.builder import build_model # Recursive build for encoders
try:
    from transformers import AutoModel, AutoTokenizer
except ImportError:
    AutoModel = None
    AutoTokenizer = None


class DualEncoderMetaModel(nn.Module):
    """
    SignCLIP Model: Two towers (Video, Text) + Projection Heads.
    """
    def __init__(self, config: dict):
        super().__init__()
        self.config = config
        
        # 1. Video Tower (Re-use existing encoder builder)
        # Expects config["video_encoder"] to be a list of layers or a valid config for build_model
        # We want to be able to load pretrained weights for this part.
        print("[SignCLIP] Building Video Tower...")
        # We wrap the video encoder list in a dict if it's not already
        video_cfg = config.get("video_encoder", [])
        # We need to know input shape? The Runner/Builder handles initial shape inference
        # But here we are the top level model.
        # We assume build_model can handle partial construction or we pass a dummy input.
        # Actually, the Runner builds THIS model, so it passes dummy input to THIS __init__?
        # No, builder.py calls class(config).
        # We might need to handle shape inference if the sub-components rely on it.
        # For now, let's assume 'auto' is handled or shapes are fixed.
        
        # Wait, build_model takes (config, input_shape).
        # We will expose a method 'build_towers(input_shape)' that the Builder can call? 
        # Or we rely on the Builder recursively building the sub-components if they are in the config?
        # The current 'build_model' supports 'encoder_decoder' by building 'encoder' and 'decoder'.
        # We should add 'dual_encoder' support in builder.py to strictly build 'video_encoder' and 'text_encoder'.
        
        # However, for this class, we just expect the MODULES to be passed in?
        # Typically, a MetaModel in this codebase holds the sub-modules.
        pass # Logic moved to builder.py for construction. This class just holds them.

    def forward(self, x, text):
        raise NotImplementedError("This class is a container. Use builder to construct.")

class SignCLIP(nn.Module):
    def __init__(self, video_encoder, text_encoder, embed_dim=256, temperature_init=0.07):
        super().__init__()
        self.video_encoder = video_encoder
        self.text_encoder = text_encoder
        self.embed_dim = embed_dim
        
        # Projection Heads (with LayerNorm)
        # Assuming encoders output (B, D_enc) or (B, T, D_enc).
        # If (B, T, D), we average pool first.
        
        # We need to know output dim of encoders.
        # For now, we assume they project to embed_dim or we add a linear layer here.
        # User requested: "Heads: Two Linear layers mapping both towers to a shared projection_dim"
        # AND "Ensure LayerNorm before dot product". 
        
        # So: Encoder -> Pooling -> Linear -> LayerNorm -> Normalize -> Dot
        
        self.video_proj = nn.Sequential(
             nn.LazyLinear(embed_dim),
             nn.LayerNorm(embed_dim)
        )
        self.text_proj = nn.Sequential(
             nn.LazyLinear(embed_dim),
             nn.LayerNorm(embed_dim)
        )
        
        # Learnable Temperature
        # init to log(1/0.07) ~ 2.659
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / temperature_init))

    def forward(self, x, text):
        # 1. Video Encode
        # x: (B, C, T, V) or whatever the video encoder expects
        video_out = self.video_encoder(x) # (B, T, D) or (B, D)
        
        # Global Pooling (Mean)
        if video_out.dim() == 3:
             # (B, T, D) -> (B, D)
             # Masking? We assume padded areas are handled or negligible for now.
             # Ideally pass masks.
             video_global = video_out.mean(dim=1)
        else:
             video_global = video_out
             
        # 2. Text Encode
        # text: (B, T_text) IDs or List[str]
        text_out = self.text_encoder(text) # (B, T, D) or (B, D)
        
        # Global Pooling (Mean) - Exclude Padding (0)
        # If output is already pooled (B, D), skip this.
        if text_out.dim() == 3:
            # Create mask from input 'text' (assuming 0 is pad)
            # We need access to 'text' input here.
            mask = (text != 0).float().unsqueeze(-1) # (B, T, 1)
            text_masked = text_out * mask
            sum_embeddings = text_masked.sum(dim=1)
            sum_mask = mask.sum(dim=1).clamp(min=1e-9) # Avoid div/0
            text_global = sum_embeddings / sum_mask
        else:
            text_global = text_out
        
        # 3. Projection
        video_embed = self.video_proj(video_global)
        text_embed = self.text_proj(text_global)
        
        return {
            "video_features": video_embed,
            "text_features": text_embed,
            "logit_scale": self.logit_scale.exp()
        }

class SimpleTextEncoder(nn.Module):
    """
    Lightweight Text Encoder for SignCLIP.
    """
    def __init__(self, vocab_size=8200, embed_dim=256, max_len=256, num_layers=2, num_heads=4):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        
        # Simple Positional Encoding
        self.max_len = max_len
        self.pe = nn.Parameter(torch.randn(1, max_len, embed_dim) * 0.02)
        
        encoder_layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=num_heads, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
    def forward(self, x):
        # x: (B, T)
        b, t = x.shape
        # Embed
        x_emb = self.embedding(x)
        
        # Add PE (sliced)
        pe = self.pe[:, :t, :]
        x_emb = x_emb + pe
        
        # Transform
        # Generating Padding Mask (True = Ignore)
        src_key_padding_mask = (x == 0)
        
        out = self.transformer(x_emb, src_key_padding_mask=src_key_padding_mask)
        return out

class BertTextEncoder(nn.Module):
    """
    BERT-based Text Encoder (Frozen by default).
    Expects Raw Text (List[str]).
    """
    def __init__(self, model_name="prajjwal1/bert-tiny", freeze=True, max_len=128):
        super().__init__()
        if AutoModel is None:
            raise ImportError("transformers library required for BertTextEncoder")
            
        print(f"[BertTextEncoder] Loading {model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.bert = AutoModel.from_pretrained(model_name)
        self.max_len = max_len
        
        if freeze:
            for param in self.bert.parameters():
                param.requires_grad = False
            print("[BertTextEncoder] BERT Frozen.")
            
    def forward(self, text):
        # text: List[str]
        device = self.bert.device
        
        # Tokenize
        encoded = self.tokenizer(
            text, 
            padding=True, 
            truncation=True, 
            max_length=self.max_len, 
            return_tensors="pt"
        ).to(device)
        
        # Forward
        outputs = self.bert(**encoded)
        
        # Return CLS or Mean? 
        # BERT Tiny CLS is often good.
        # last_hidden_state: (B, T, D)
        # pooler_output: (B, D) -> Tanh(Dense(CLS))
        
        # Let's use MEAN pooling of last_hidden_state for better semantics?
        # Or just CLS. TinyBERT CLS is explicitly trained.
        # Let's try CLS (pooler_output) first.
        return outputs.pooler_output # (B, D)
