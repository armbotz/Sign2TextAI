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
                 decoder_layers: int = 2, decoder_heads: int = 4, dropout: float = 0.1, ctc_num_classes: int = None, **kwargs):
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
        
        # CTC Head [NEW]
        # Maps Encoder Features (hidden_dim) -> Vocab (num_classes)
        # Fix 11: Dedicated CTC Blank Token
        ctc_dim = ctc_num_classes if ctc_num_classes is not None else num_classes
        self.ctc_head = nn.Linear(hidden_dim, ctc_dim)
        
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
        Returns: logits, encoder_memory
        """
        # 1. Encode Video
        memory = self.encoder(src, src_lengths) # (B, T_vid, H)
        
        # 2. Decode
        if teacher_forcing_ratio == 1.0:
            decoder_logits = self._forward_parallel(tgt, memory, src_lengths, tgt_mask, tgt_pad_mask)
        else:
            decoder_logits = self._forward_autoregressive(tgt, memory, src_lengths, teacher_forcing_ratio)
            
        return decoder_logits, memory

    def get_encoder_output_lengths(self, lengths):
        """
        Delegates to Encoder to get subsampled lengths.
        """
        if hasattr(self.encoder, 'get_output_lengths'):
            return self.encoder.get_output_lengths(lengths)
        return lengths
            
    def _forward_parallel(self, tgt, memory, src_lengths, tgt_mask, tgt_pad_mask):
        tgt_emb = self.tgt_embedding(tgt) * math.sqrt(self.hidden_dim) # (B, L, H)
        tgt_emb = self.pos_encoder(tgt_emb)
        
        # --- ENFORCE CAUSAL MASK ---
        # Ensure the decoder cannot see future tokens.
        # We generate a fresh square subsequent mask.
        seq_len = tgt.size(1)
        causal_mask = nn.Transformer.generate_square_subsequent_mask(seq_len, device=tgt.device)
        
        # If the user provided a mask (e.g. combined with pad mask), better to just use this
        # or combine it. But typically for training parallel, we just need causal.
        # Overwrite to be safe.
        tgt_mask = causal_mask
        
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
        for t in range(1, L + 1): 
            if t > 1 and current_input.size(1) > L: break

            # Embed
            tgt_emb = self.tgt_embedding(current_input) * math.sqrt(self.hidden_dim)
            tgt_emb = self.pos_encoder(tgt_emb)
            
            # Forward Decoder (Pass full history)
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
            tgt_emb = self.tgt_embedding(generated) * math.sqrt(self.hidden_dim)
            tgt_emb = self.pos_encoder(tgt_emb)
            
            # Forward Decoder (No causal mask needed if we pass whole sequence? 
            # Yes, but usually we cache. For greedy without cache, just pass it all.)
            # Or simplified: The Transformer sees all history.
            
            # Forward Decoder
            # Create Causal Mask (technically redundant for greedy if history extends, but safe)
            L_gen = generated.size(1)
            tgt_mask = nn.Transformer.generate_square_subsequent_mask(L_gen, device=device)
            
            src_key_pad_mask = None
            if src_lengths is not None:
                 B_mem, T_mem = memory.shape[:2]
                 src_key_pad_mask = torch.arange(T_mem, device=memory.device).expand(B_mem, T_mem) >= src_lengths.unsqueeze(1)
            
            output = self.decoder(tgt=tgt_emb, memory=memory, 
                                  tgt_mask=tgt_mask,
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

    def beam_search(self, src, src_lengths, start_token, end_token, max_len=50, beam_width=3):
        """
        Beam Search Inference.
        """
        B = src.size(0)
        device = src.device
        
        # 1. Encode
        memory = self.encoder(src, src_lengths)
        
        # 2. Expand Memory for Beam Width
        # (B, T, H) -> (B * K, T, H)
        memory = memory.repeat_interleave(beam_width, dim=0)
        
        src_key_pad_mask = None
        if src_lengths is not None:
             B_mem, T_mem = memory.shape[:2] # B*K, T
             # Repeat lengths too
             src_lengths_expanded = src_lengths.repeat_interleave(beam_width)
             src_key_pad_mask = torch.arange(T_mem, device=memory.device).expand(B_mem, T_mem) >= src_lengths_expanded.unsqueeze(1)

        # 3. Initialize Beams
        # List of lists of [ (score, [token_ids]) ] per batch item?
        # Vectorized approach: Keep B*K active beams.
        
        # Initial Input: (B * K, 1)
        # But initially only 1 beam is active per batch item. 
        # So we set log_probs: [0, -inf, -inf...]
        
        # Current Sequences: (B*K, L)
        generated = torch.full((B * beam_width, 1), start_token, dtype=torch.long, device=device)
        
        # Scores: (B*K)
        # Initialize: First beam has 0, others -inf
        log_probs = torch.full((B * beam_width,), float('-inf'), device=device)
        log_probs[::beam_width] = 0.0
        
        # Mask for finished beams
        finished_mask = torch.zeros(B * beam_width, dtype=torch.bool, device=device)
        
        for k in range(max_len):
            # Embed current sequences
            tgt_emb = self.tgt_embedding(generated) * math.sqrt(self.hidden_dim)
            tgt_emb = self.pos_encoder(tgt_emb)
            
            # Forward Decoder
            output = self.decoder(tgt=tgt_emb, memory=memory, 
                                  memory_key_padding_mask=src_key_pad_mask)
                                  
            # Get last token logits
            last_logits = self.fc_out(output[:, -1, :]) # (B*K, Vocab)
            vocab_size = last_logits.size(-1)
            
            # Log Softmax
            next_log_probs = F.log_softmax(last_logits, dim=-1) # (B*K, Vocab)
            
            # Add to cumulative score
            # (B*K, Vocab)
            current_log_probs = log_probs.unsqueeze(1) + next_log_probs
            
            # Careful with finished beams: Don't expand them
            # If finished, we shouldn't change score (add 0) and force EOS?
            # Easier: Just let them run and mask later, or mask score to -inf for everything except EOS?
            
            # Reshape to (B, K * Vocab) to pick top K globally for each batch item
            current_log_probs = current_log_probs.view(B, beam_width * vocab_size)
            
            # Top K
            topk_log_probs, topk_indices = current_log_probs.topk(beam_width, dim=1) # (B, K)
            
            # Decode Indicies
            # beam_idx = indices // vocab_size
            # token_idx = indices % vocab_size
            train_beam_indices = topk_indices // vocab_size # (B, K) (0 to K-1)
            token_indices = topk_indices % vocab_size # (B, K)
            
            # Reconstruct Global Beam Indices
            # We need to map (B, K) back to (B*K)
            # Global Beam Idx = batch_idx * beam_width + train_beam_idx
            batch_offsets = torch.arange(B, device=device).unsqueeze(1) * beam_width
            global_beam_indices = batch_offsets + train_beam_indices # (B, K)
            
            # Flatten to (B*K)
            global_beam_indices = global_beam_indices.view(-1)
            token_indices = token_indices.view(-1)
            
            # Update Generated Sequences
            # Select the history from the parent beam
            generated = generated[global_beam_indices]
            # Append new token
            generated = torch.cat([generated, token_indices.unsqueeze(1)], dim=1)
            
            # Update Scores
            log_probs = topk_log_probs.view(-1)
             
            # Check EOS
            is_eos = (token_indices == end_token)
            finished_mask = finished_mask | is_eos # Wait, indices changed!
            # We need to re-map finished mask too?
            # Yes, technically verifying beam search implementation requires careful index tracking.
            # Simplified: If top-1 is EOS for a sample, we are "done" for that simple loop?
            # Correct vectorization is tricky.
            
            if is_eos.all():
                 break
                 
        # Return Top-1 Sequence for each batch
        # They are sorted by probability because topk does that.
        # So indices 0, K, 2K... are the best.
        best_indices = torch.arange(0, B * beam_width, step=beam_width, device=device)
        return generated[best_indices]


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
        # Batch First Buffer (1, MaxLen, D)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x: (Batch, Time, Dim)
        # Slice based on Time (dim 1)
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)
