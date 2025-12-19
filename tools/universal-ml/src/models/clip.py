import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import DistilBertModel, DistilBertTokenizer
from .architectures.conformer import ConformerModel

class SignCLIPModel(nn.Module):
    """
    Contrastive Language-Image Pre-Training (but for Sign Language).
    Aligns Conformer (Video) embeddings with DistilBERT (Text) embeddings.
    """
    def __init__(self, vocab_size, input_dim=602, hidden_dim=256, num_layers=4, nhead=4, dropout=0.1, **kwargs):
        super().__init__()
        
        # --- 1. Video Encoder (Student) ---
        # Using Conformer to encode sign language video into a single vector
        # We assume Conformer outputs a sequence, we will pool it.
        # num_classes here is dummy, we will take the features before the final layer usually.
        # But Conformer structure expects a num_classes for the final FC.
        # We will use hidden_dim as num_classes to get a feature vector.
        self.video_encoder = ConformerModel(
            num_classes=hidden_dim, # Output raw features
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            nhead=nhead,
            dropout=dropout
        )
        
        # Project Video to Shared Embedding Space (e.g. 512)
        # DistilBERT outputs 768. Let's project both to 512.
        self.embed_dim = 512
        # --- Projection Head (MLP) ---
        # Decouples encoder features from alignment task.
        # Linear -> ReLU -> Linear
        self.video_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), 
            nn.ReLU(),
            nn.Linear(hidden_dim, self.embed_dim)
        )
        
        # --- 2. Text Encoder (Teacher) ---
        # Frozen Pre-trained LLM
        print("Loading DistilBERT for CLIP (Frozen)...")
        self.text_encoder = DistilBertModel.from_pretrained('distilbert-base-uncased')
        
        # Freeze Text Encoder
        for param in self.text_encoder.parameters():
            param.requires_grad = False
            
        # Project Text to Shared Embedding Space
        # DistilBERT hidden size is 768
        self.text_proj = nn.Linear(768, self.embed_dim)
        
        # Learnable Temperature (Logit Scale)
        self.logit_scale = nn.Parameter(torch.ones([]) * torch.log(torch.tensor(14.0))) # Start at exp(2.6) ~ 14

    def forward(self, kps, lengths, token_ids=None, attention_mask=None):
        """
        Returns:
            video_features (Batch, EmbedDim)
            text_features (Batch, EmbedDim)
        """
        # --- 1. Video Encoding ---
        # Conformer Output: (Batch, Time, Dim) because we passed num_classes=hidden_dim
        # actually Conformer fc returns (Batch, Time, num_classes)
        # Wait, Conformer code: self.fc(x) where x is (Batch, Time, Hidden)
        video_out = self.video_encoder(kps, lengths) # (Batch, Time, Hidden)
        
        # Pooling: Mean Pooling over Time (masking padding)
        # lengths: (Batch,)
        mask = torch.arange(video_out.size(1), device=video_out.device).expand(video_out.size(0), video_out.size(1)) < lengths.unsqueeze(1)
        mask = mask.unsqueeze(-1).float()
        
        # Sum / Count
        video_sum = (video_out * mask).sum(dim=1)
        video_count = mask.sum(dim=1).clamp(min=1e-6)
        video_pooled = video_sum / video_count # (Batch, Hidden)
        
        video_features = self.video_proj(video_pooled)
        video_features = F.normalize(video_features, p=2, dim=1)
        
        # --- 2. Text Encoding ---
        # token_ids coming from PyTorchAdapter might be custom BPE.
        # But DistilBERT needs its own tokenizer output.
        # We rely on PyTorchAdapter to pass the raw text and we re-tokenize OR 
        # we accept that PyTorchAdapter must tokenize for DistilBERT.
        # Actually, simpler: Pass separate 'clip_input_ids' and 'clip_mask'.
        
        text_features = None
        if token_ids is not None:
             # DistilBERT Forward
             # We assume token_ids are from DistilBertTokenizer
             device_ids = token_ids.to(kps.device)
             device_mask = attention_mask.to(kps.device) if attention_mask is not None else None
             
             with torch.no_grad():
                 text_out = self.text_encoder(input_ids=device_ids, attention_mask=device_mask)
                 # CLS Token is at index 0 (usually)
                 # DistilBERT output[0] is (Batch, Seq, 768)
                 # We take [CLS] token representation
                 cls_token = text_out.last_hidden_state[:, 0, :] # (Batch, 768)
             
             text_features = self.text_proj(cls_token) # Project to 512
             text_features = F.normalize(text_features, p=2, dim=1)
             
        return video_features, text_features, self.logit_scale.exp()
