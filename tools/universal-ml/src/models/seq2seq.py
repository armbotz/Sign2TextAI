import torch
import torch.nn as nn
import torch.nn.functional as F

class Seq2SeqModel(nn.Module):
    """
    Encoder-Decoder Architecture for ASL Translation.
    - Encoder: Conformer (Video -> Context)
    - Decoder: Transformer (Context + Text -> Text)
    - Aux Head: Counter (Context -> Word Count)
    """
    def __init__(self, encoder: nn.Module, num_classes: int, hidden_dim: int = 256, 
                 decoder_layers: int = 2, decoder_heads: int = 4, dropout: float = 0.1, **kwargs):
        super().__init__()
        
        self.encoder = encoder
        self.num_classes = num_classes
        self.hidden_dim = hidden_dim
        
        # Decoder
        decoder_layer = nn.TransformerDecoderLayer(d_model=hidden_dim, nhead=decoder_heads, 
                                                 dim_feedforward=hidden_dim*4, dropout=dropout,
                                                 batch_first=True) # Important: Batch First!
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=decoder_layers)
        
        # Heads
        self.fc_out = nn.Linear(hidden_dim, num_classes)
        
        # Counter Head REMOVED
        
        # Embedding for Text Tokens (Target)
        self.tgt_embedding = nn.Sequential(
            nn.Embedding(num_classes, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout)
        )
        
        # Positional Encoding for Decoder
        self.pos_encoder = PositionalEncoding(hidden_dim, dropout=dropout)

    def forward(self, src, src_lengths, tgt, tgt_mask=None, tgt_pad_mask=None, teacher_forcing_ratio=1.0):
        """
        Training Forward Pass.
        Supports Teacher Forcing (1.0) or Scheduled Sampling (< 1.0).
        """
        # 1. Encode Video
        memory = self.encoder(src, src_lengths) # (B, T_vid, H)
        
        # 2. Counter Prediction (REMOVED)
        # ...
            
        # 3. Decode
        # If perfect Teacher Forcing (Standard Transformer Training), use Parallel Forward
        if teacher_forcing_ratio == 1.0:
            return self._forward_parallel(tgt, memory, src_lengths, tgt_mask, tgt_pad_mask)
        else:
            return self._forward_autoregressive(tgt, memory, src_lengths, teacher_forcing_ratio)
            
    def _forward_parallel(self, tgt, memory, src_lengths, tgt_mask, tgt_pad_mask):
        tgt_emb = self.tgt_embedding(tgt) # (B, L, H)
        tgt_emb = self.pos_encoder(tgt_emb)
        
        src_key_pad_mask = None
        if src_lengths is not None:
             B, T = memory.shape[:2]
             src_key_pad_mask = torch.arange(T, device=memory.device).expand(B, T) >= src_lengths.unsqueeze(1)
             
        output = self.decoder(tgt=tgt_emb, memory=memory, 
                              tgt_mask=tgt_mask, 
                              tgt_key_padding_mask=tgt_pad_mask,
                              memory_key_padding_mask=src_key_pad_mask)
                              
        return self.fc_out(output) # (B, L, Vocab)

    def _forward_autoregressive(self, tgt, memory, src_lengths, teacher_forcing_ratio):
        """
        Scheduled Sampling Loop (Slower but forces learning).
        tgt: (B, L) - Includes [BOS], Excludes [EOS] usually.
        """
        B, L = tgt.size()
        device = tgt.device
        
        # We need to construct the sequence step-by-step
        # initial input: [BOS]
        # output storage
        logits_seq = []
        
        # Current input sequence (starts with BOS)
        current_input = tgt[:, 0:1] # (B, 1)
        
        src_key_pad_mask = None
        if src_lengths is not None:
             B_mem, T_mem = memory.shape[:2]
             src_key_pad_mask = torch.arange(T_mem, device=memory.device).expand(B_mem, T_mem) >= src_lengths.unsqueeze(1)

        # Loop for L steps (predicting positions 1 to L)
        for t in range(1, L + 1): # If tgt has L tokens (BOS..Last), effective output L tokens?
            # Wait, standard forward returns (B, L, V). 
            # If tgt is [BOS, A, B], output is prediction for [A, B, C].
            # So we iterate L times.
            if t > 1 and current_input.size(1) > L: break

            # Embed
            tgt_emb = self.tgt_embedding(current_input)
            tgt_emb = self.pos_encoder(tgt_emb)
            
            # Forward Decoder (Pass full history)
            # Efficient implementation would use cache, but here we just re-run for simplicity/compatibility
            # Make causal mask for current length
            curr_len = current_input.size(1)
            curr_mask = nn.Transformer.generate_square_subsequent_mask(curr_len, device=device)
            
            output = self.decoder(tgt=tgt_emb, memory=memory, 
                                  tgt_mask=curr_mask,
                                  memory_key_padding_mask=src_key_pad_mask)
            
            # Predict next token from the last position
            step_logits = self.fc_out(output[:, -1, :]) # (B, Vocab)
            logits_seq.append(step_logits.unsqueeze(1))
            
            if t < L:
                # Decide next input token
                use_teacher = (torch.rand(1).item() < teacher_forcing_ratio)
                
                if use_teacher:
                    next_token = tgt[:, t].unsqueeze(1) # Ground Truth
                else:
                    next_token = torch.argmax(step_logits, dim=-1).unsqueeze(1) # Model Prediction
                
                current_input = torch.cat([current_input, next_token], dim=1)
                
        return torch.cat(logits_seq, dim=1) # (B, L, Vocab)

    def generate(self, src, src_lengths, start_token, end_token, max_len=50):
        """
        Greedy Search Inference.
        """
        B = src.size(0)
        device = src.device
        
        # 1. Encode
        memory = self.encoder(src, src_lengths)
        
        # 2. Initialize Decoder Input
        # (B, 1) filled with SOS
        generated = torch.full((B, 1), start_token, dtype=torch.long, device=device)
        
        finished = torch.zeros(B, dtype=torch.bool, device=device)
        
        for k in range(max_len):
            # Embed current sequence
            tgt_emb = self.tgt_embedding(generated)
            tgt_emb = self.pos_encoder(tgt_emb)
            
            # Forward Decoder (No causal mask needed if we pass whole sequence? 
            # Yes, but usually we cache. For greedy without cache, just pass it all.)
            # Or simplified: The Transformer sees all history.
            
            src_key_pad_mask = None
            if src_lengths is not None:
                 B_mem, T_mem = memory.shape[:2]
                 src_key_pad_mask = torch.arange(T_mem, device=memory.device).expand(B_mem, T_mem) >= src_lengths.unsqueeze(1)
            
            output = self.decoder(tgt=tgt_emb, memory=memory, 
                                  memory_key_padding_mask=src_key_pad_mask)
                                  
            # Get last token logits
            last_logits = self.fc_out(output[:, -1, :]) # (B, Vocab)
            next_token = torch.argmax(last_logits, dim=-1) # (B,)
            
            # Append
            generated = torch.cat([generated, next_token.unsqueeze(1)], dim=1)
            
            # Check for EOS
            is_eos = (next_token == end_token)
            finished = finished | is_eos
            
            if finished.all():
                break
                
            if finished.all():
                break
                
        return generated

import math

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return self.dropout(x + self.pe[:, :x.size(1)])
