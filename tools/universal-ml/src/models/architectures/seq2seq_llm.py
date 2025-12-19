import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM
from .dual_conformer import DualConformerModel

class Seq2SeqLLM(nn.Module):
    """
    Seq2Seq Adapter using a Frozen LLM (e.g., Gemma 3) as the Decoder.
    
    Structure:
    1. Visual Encoder (DualConformer) -> (B, T_vis, D_enc)
    2. Projector -> (B, T_vis, D_llm)
    3. Frozen LLM -> Causal Modeling on [Visual_Prompts, Text_Tokens]
    """
    def __init__(self, 
                 num_classes, # Not used directly if using LLM tokenizer, but kept for interface compatibility
                 input_dim=602,
                 hidden_dim=256,
                 llm_name="google/gemma-3-270m",
                 adapter_dim=None, # Dim of LLM embeddings. If None, auto-detect
                 gradient_checkpointing=False,
                 **kwargs):
        super().__init__()
        
        # 1. Visual Encoder (Trainable)
        # We assume DualConformer for now as per plan
        self.encoder = DualConformerModel(
            num_classes=num_classes, # Irrelevant for encoder but required by init API
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            **kwargs
        )
        
        # 2. Frozen LLM
        print(f"❄️ Loading Frozen LLM: {llm_name}...")
        self.llm = AutoModelForCausalLM.from_pretrained(llm_name, trust_remote_code=True)
        
        # Freeze LLM
        for param in self.llm.parameters():
            param.requires_grad = False
        self.llm.eval() # Set to eval mode logic
        
        if gradient_checkpointing:
            print("❄️  Enabled Gradient Checkpointing for LLM (Trades Compute for Memory)!")
            self.llm.gradient_checkpointing_enable() 
            # Note: Gradient Checkpointing might require use_cache=False in forward
            self.llm.config.use_cache = False
            
        # Get LLM Hidden Dimension
        # Gemma: hidden_size?
        if hasattr(self.llm.config, 'hidden_size'):
            self.llm_dim = self.llm.config.hidden_size
        elif hasattr(self.llm.config, 'd_model'):
            self.llm_dim = self.llm.config.d_model
        else:
            # Fallback for 270m if config is obscure
            # We can verify by checking embedding layer
            self.llm_dim = self.llm.get_input_embeddings().weight.shape[1]
            
        print(f"   -> LLM Dim: {self.llm_dim}")
        
        # 3. Projector (Trainable)
        # Bridges Encoder (hidden_dim) to LLM (llm_dim)
        self.projector = nn.Sequential(
            nn.Linear(hidden_dim, self.llm_dim),
            nn.LayerNorm(self.llm_dim),
            nn.GELU(),
            nn.Linear(self.llm_dim, self.llm_dim)
        )
        
        print("🏗️ Initialized Seq2SeqLLM (DualConformer -> SoftPrompt -> Frozen Gemma)")

    def forward(self, x, lengths=None, token_ids=None, token_lengths=None, **kwargs):
        """
        x: (B, T_vis, D_in) - Visual Input
        token_ids: (B, T_text) - Target Text Tokens
        """
        B = x.shape[0]
        
        # --- 1. Encode Visuals ---
        # (B, T_vis, 256)
        visual_feats = self.encoder(x, lengths=lengths)
        
        # --- 2. Project to Soft Prompts ---
        # (B, T_vis, D_llm)
        visual_prompts = self.projector(visual_feats)
        
        # --- 3. Prepare Text Embeddings ---
        if token_ids is None:
            # Inference Mode (Not implemented fully yet, requires generation loop)
            # For now, just return prompts for debugging or generation hooks
            return visual_prompts
            
        # (B, T_text, D_llm)
        # We rely on the LLM's embedding layer
        text_embeds = self.llm.get_input_embeddings()(token_ids)
        
        # --- 4. Concatenate [Prompts, Text] ---
        # Input: [Visual, Text]
        # (B, T_vis + T_text, D_llm)
        inputs_embeds = torch.cat([visual_prompts, text_embeds], dim=1)
        
        # --- 5. Create Attention Mask ---
        # Visual Mask: 1 for valid frames, 0 for padding
        T_vis = visual_feats.shape[1]
        vis_mask = torch.ones((B, T_vis), device=x.device)
        if lengths is not None:
             # mask[b, t] = 0 if padding (Wait, HF uses 1=Attend, 0=Mask)
             pad_mask = torch.arange(T_vis, device=x.device).expand(B, T_vis) < lengths.unsqueeze(1)
             vis_mask = pad_mask.long()
             
        # Text Mask: 1 for valid tokens, 0 for padding (usually 0 is pad id)
        # We can assume token_ids != 0 (or whatever pad id is).
        # But safest is to usage token_lengths if available
        T_text = token_ids.shape[1]
        text_mask = torch.ones((B, T_text), device=x.device)
        if token_lengths is not None:
            pad_mask = torch.arange(T_text, device=x.device).expand(B, T_text) < token_lengths.unsqueeze(1)
            text_mask = pad_mask.long()
            
        # Combined Mask
        attention_mask = torch.cat([vis_mask, text_mask], dim=1)
        
        # --- 6. Create Labels ---
        # We want to calculate loss ONLY on Text, NOT on Visual prompts.
        # HF convention: Label = -100 means ignore.
        
        # Visual Labels: All -100
        vis_labels = torch.full((B, T_vis), -100, dtype=torch.long, device=x.device)
        
        # Text Labels: The token_ids themselves
        # However, we must mask padding tokens in labels too!
        text_labels = token_ids.clone()
        # Apply mask to labels
        # if text_mask is 0, label should be -100
        text_labels[text_mask == 0] = -100
        
        labels = torch.cat([vis_labels, text_labels], dim=1)
        
        # --- 7. Forward Pass through Frozen LLM ---
        # We use inputs_embeds arg
        outputs = self.llm(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            labels=labels,
            return_dict=True
        )
        
        # Return dict with loss
        return {'loss': outputs.loss}

    def save(self, path):
         # We only save the Encoder + Projector!
         # LLM is frozen.
         torch.save({
             'encoder': self.encoder.state_dict(),
             'projector': self.projector.state_dict()
         }, path)
         
    def load(self, path):
        checkpoint = torch.load(path)
        self.encoder.load_state_dict(checkpoint['encoder'])
        self.projector.load_state_dict(checkpoint['projector'])

    def get_checkpoint_state_dict(self):
        """
        Returns only trainable parameters for checkpointing.
        Saves ~1GB -> ~100MB.
        """
        return {k: v for k, v in self.state_dict().items() if "llm." not in k}
    
    def load_checkpoint_state_dict(self, state_dict):
        """
        Custom loader for filter state dict.
        """
        # Strict=False because state_dict is missing llm keys
        self.load_state_dict(state_dict, strict=False)

    def generate(self, x, lengths, bos_token_id, eos_token_id, max_len=50):
        """
        Greedy Generation for Validation Metrics.
        """
        B = x.shape[0]
        
        # 1. Encode Visuals
        visual_feats = self.encoder(x, lengths=lengths)
        visual_prompts = self.projector(visual_feats) # (B, T_vis, D_llm)
        
        # 2. visual attention mask
        T_vis = visual_prompts.shape[1]
        vis_mask = torch.ones((B, T_vis), device=x.device)
        if lengths is not None:
             pad_mask = torch.arange(T_vis, device=x.device).expand(B, T_vis) < lengths.unsqueeze(1)
             vis_mask = pad_mask.long()
             
        # 3. Generate using LLM
        # We need to pass inputs_embeds. But HF generate() with inputs_embeds is tricky 
        # because it expects to append new tokens. 
        # Standard way: Use 'inputs_embeds' for prompt, but then we can't easily auto-regress without custom loop
        # UNLESS the model supports it. Gemma should.
        
        # However, generate() usually takes input_ids. If we give inputs_embeds,
        # we must provide EVERYTHING as embeds, or use a specific hook.
        
        # Simpler approach: Manual Auto-Regression loop (Greedy)
        # Because mixing input_ids and inputs_embeds in HF generate() is often buggy.
        
        current_ids = torch.full((B, 1), bos_token_id, dtype=torch.long, device=x.device)
        finished = torch.zeros(B, dtype=torch.bool, device=x.device)
        
        for _ in range(max_len):
            # Embed text so far
            text_embeds = self.llm.get_input_embeddings()(current_ids)
            
            # Concat [Visual, Text]
            inputs_embeds = torch.cat([visual_prompts, text_embeds], dim=1)
            
            # Mask
            T_text = current_ids.shape[1]
            text_mask = torch.ones((B, T_text), device=x.device)
            attention_mask = torch.cat([vis_mask, text_mask], dim=1)
            
            # Forward
            outputs = self.llm(inputs_embeds=inputs_embeds, attention_mask=attention_mask)
            logits = outputs.logits[:, -1, :] # Last token logits
            
            # Greedy
            next_token = torch.argmax(logits, dim=-1).unsqueeze(1)
            
            # Append
            current_ids = torch.cat([current_ids, next_token], dim=1)
            
            # Check EOS
            is_eos = (next_token.squeeze(1) == eos_token_id)
            finished = finished | is_eos
            
            if finished.all():
                break
                
        return current_ids

