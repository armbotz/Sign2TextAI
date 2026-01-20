import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Any, Dict, Tuple, List
from pathlib import Path
from torchmetrics.text import WordErrorRate, BLEUScore, CharErrorRate

from .base import BaseModelAdapter
from utils.logging import get_logger

logger = get_logger(__name__)

class PyTorchAdapter(BaseModelAdapter):
    """
    Generic Adapter for PyTorch models.
    Handles device placement, training steps, and checkpointing.
    """
    def __init__(self, config: dict, device: str, steps_per_epoch: int = None):
        super().__init__(config, device)
        self.device = device
        self.config = config
        
        # Mode: 'pretrain' or 'finetune'
        self.mode = config.get('training', {}).get('mode', 'finetune')
        self.architecture = config.get('model', {}).get('architecture', 'conformer')
        
        # Tokenizer Setup
        # Tokenizer Setup
        tokenizer_name = config.get('model', {}).get('tokenizer_name', None)
        
        if tokenizer_name and str(tokenizer_name).endswith(".json"):
             # Local JSON Tokenizer
             from tokenizers import Tokenizer
             try:
                 self.tokenizer = Tokenizer.from_file(tokenizer_name)
                 print(f"Loaded Tokenizer from File {tokenizer_name}")
             except Exception as e:
                 raise ValueError(f"Failed to load tokenizer from file {tokenizer_name}: {e}")
        elif tokenizer_name:
             # HuggingFace AutoTokenizer
             from transformers import AutoTokenizer
             try:
                 self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, use_fast=True)
                 print(f"Loaded AutoTokenizer {tokenizer_name}")
             except Exception as e:
                 raise ValueError(f"Failed to load AutoTokenizer {tokenizer_name}: {e}")
        else:
             # Default Fallback
             from tokenizers import Tokenizer
             tokenizer_path = Path(__file__).parent.parent / "data" / "tokenizer.json"
             if not tokenizer_path.exists():
                  raise FileNotFoundError(f"Tokenizer not found at {tokenizer_path}")
             self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
             print(f"Loaded Default Tokenizer from {tokenizer_path}")
             
        # Normalize Vocab Size Access
        if hasattr(self.tokenizer, 'get_vocab_size'):
             self.vocab_size = self.tokenizer.get_vocab_size()
        else:
             self.vocab_size = len(self.tokenizer)

        
        # --- RESOLVE SPECIAL IDS ONCE ---
        # Priority: 1. Tokenizer Attribute, 2. Standard Token Strings, 3. Hardcoded Fallbacks
        
        # BOS
        if hasattr(self.tokenizer, 'bos_token_id') and self.tokenizer.bos_token_id is not None:
            self.bos_id = self.tokenizer.bos_token_id
        else:
            self.bos_id = self.tokenizer.token_to_id("[BOS]") or \
                          self.tokenizer.token_to_id("<s>") or \
                          self.tokenizer.token_to_id("[CLS]") or 1

        # EOS
        if hasattr(self.tokenizer, 'eos_token_id') and self.tokenizer.eos_token_id is not None:
            self.eos_id = self.tokenizer.eos_token_id
        else:
            self.eos_id = self.tokenizer.token_to_id("[EOS]") or \
                          self.tokenizer.token_to_id("</s>") or \
                          self.tokenizer.token_to_id("[SEP]") or 2
                          
        # PAD
        if hasattr(self.tokenizer, 'pad_token_id') and self.tokenizer.pad_token_id is not None:
            self.pad_id = self.tokenizer.pad_token_id
        else:
            self.pad_id = self.tokenizer.token_to_id("[PAD]") or \
                          self.tokenizer.token_to_id("<pad>") or 0

        # UNK
        if hasattr(self.tokenizer, 'unk_token_id') and self.tokenizer.unk_token_id is not None:
            self.unk_id = self.tokenizer.unk_token_id
        else:
            self.unk_id = self.tokenizer.token_to_id("[UNK]") or \
                          self.tokenizer.token_to_id("<unk>") or 3
        
        # Fix 11: Dedicated CTC Blank Token (Collision Fix)
        # We append a dedicated blank token to the vocabulary for CTC.
        # It is NOT part of the decoder vocabulary, only for CTC.
        self.ctc_blank_idx = self.vocab_size # Just after last real token
        self.ctc_vocab_size = self.vocab_size + 1
        
        # Backward compatibility for old code referencing blank_idx (deprecated)
        self.blank_idx = self.ctc_blank_idx # Now points to dedicated token, not PAD (0)
                          
        print(f"🆔 Special IDs Resolved: BOS={self.bos_id}, EOS={self.eos_id}, PAD={self.pad_id}, UNK={self.unk_id}")
        print(f"🆔 CTC Config: Blank Index={self.ctc_blank_idx}, CTC Vocab Size={self.ctc_vocab_size}")
             
        # We use the existing vocab size, no need to add +1 if we reuse PAD
        # But we must ensure the model output size matches vocab_size
        # The model init likely uses config['model']['num_classes'] or similar.
        # Let's check how _init_model uses it.
        
        # New: Tokenizer for CLIP (DistilBERT)
        self.clip_tokenizer = None
        if config.get('model', {}).get('architecture') == 'clip':
             from transformers import DistilBertTokenizer
             self.clip_tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
             
        # Initialize Model
        # Check input type for Tokenized Data
        self.input_type = config.get('model', {}).get('input_type', 'continuous') # 'continuous' or 'tokens'
        
        self.src_embedding = None
        if self.input_type == 'tokens':
             # Defaults from tokenizer script
             kmeans_k = config.get('model', {}).get('kmeans_k', 2048)
             self.k_values = config.get('model', {}).get('k_values', None) # Multi-K List
             
             # Handle Stringified List for k_values
             if isinstance(self.k_values, str):
                 try:
                     import ast
                     self.k_values = ast.literal_eval(self.k_values)
                 except:
                     pass

             embedding_dim = config.get('model', {}).get('token_embed_dim', None) 
             if embedding_dim is None:
                 embedding_dim = config.get('model', {}).get('input_dim', 64) # Fallback to input_dim default
             
             # Safety: If input_dim is huge (feature dim), force default 64 if token_embed_dim wasn't explicit
             if embedding_dim > 1000 and config.get('model', {}).get('token_embed_dim') is None:
                  embedding_dim = 64
                  print(f"⚠️  Input Dim {config.get('model', {}).get('input_dim')} seems like Feature Dim. Defaulting Embedding Dim to 64.")
             
             # --- Initialization Logic Refactor ---
             self.component_mode = False
             components = config.get('model', {}).get('components', None)
             
             if self.k_values and (isinstance(self.k_values, list) or "ListConfig" in str(type(self.k_values))):
                # --- 1. Multi-K Mode (Legacy Global) ---
                self.src_embeddings = nn.ModuleList()
                self.token_pad_idxs = []
                total_concat_dim = 0
                
                # Determine Global Pad Index (e.g. 2048)
                global_pad_idx = max(self.k_values)
                global_vocab_sz = global_pad_idx + 2 
                
                for k in self.k_values:
                    emb = nn.Embedding(num_embeddings=global_vocab_sz, embedding_dim=embedding_dim, padding_idx=global_pad_idx)
                    self.src_embeddings.append(emb)
                    self.token_pad_idxs.append(global_pad_idx)
                    total_concat_dim += embedding_dim
                    
                self.src_embeddings.to(device)
                
                # Projection Layer
                target_model_dim = config.get('model', {}).get('input_dim', 512) 
                token_embed_dim = config.get('model', {}).get('token_embed_dim', 64)
                
                # Check consistency
                if token_embed_dim != embedding_dim:
                    # Re-init if needed (logic from before)
                    pass

                self.multi_k_projection = nn.Linear(total_concat_dim, target_model_dim)
                self.multi_k_projection.to(device)
                
                print(f"🧩 Input Type: MULTI-K TOKENS. Ks={self.k_values}. TotalDim={total_concat_dim}")

             elif components:
                 # --- 2. Component-Based Mode (V2) ---
                 self.component_mode = True
                 self.comp_embeddings = nn.ModuleDict()
                 total_concat_dim = 0
                 
                 # Use Global Pad Index from Data Loader default (2048) to prevent OOB
                 # Ideally this should be passed in config, but we hardcode safe default to match asl.py
                 GLOBAL_PAD_IDX = 2048
                 
                 # Hands (Shared)
                 if 'hands' in components:
                     hand_ks = components['hands']['k_values']
                     hand_vocab = GLOBAL_PAD_IDX + 2
                     hand_list = nn.ModuleList([
                         nn.Embedding(hand_vocab, embedding_dim, padding_idx=GLOBAL_PAD_IDX) for k in hand_ks
                     ])
                     self.comp_embeddings['hands'] = hand_list
                     # Used twice (L+R)
                     total_concat_dim += (len(hand_ks) * embedding_dim * 2)
                 
                 # Face
                 if 'face' in components:
                     face_ks = components['face']['k_values']
                     face_vocab = GLOBAL_PAD_IDX + 2
                     face_list = nn.ModuleList([
                         nn.Embedding(face_vocab, embedding_dim, padding_idx=GLOBAL_PAD_IDX) for k in face_ks
                     ])
                     self.comp_embeddings['face'] = face_list
                     total_concat_dim += (len(face_ks) * embedding_dim)
                     
                 # Pose
                 if 'pose' in components:
                     pose_ks = components['pose']['k_values']
                     pose_vocab = GLOBAL_PAD_IDX + 2
                     pose_list = nn.ModuleList([
                         nn.Embedding(pose_vocab, embedding_dim, padding_idx=GLOBAL_PAD_IDX) for k in pose_ks
                     ])
                     self.comp_embeddings['pose'] = pose_list
                     total_concat_dim += (len(pose_ks) * embedding_dim)
                     
                 self.comp_embeddings.to(device)
                 
                 # Projection Layer
                 target_model_dim = config.get('model', {}).get('input_dim', 512)
                 self.multi_k_projection = nn.Linear(total_concat_dim, target_model_dim)
                 self.multi_k_projection.to(device)
                 
                 print(f"🧩 Input Type: COMPONENTS. Total Fusion Dim: {total_concat_dim}")
                 
             else:
                 # --- 3. Single-K Mode (Legacy) ---
                 # Embedding Vocab: [0..K-1] + [PAD=K] + [MASK=K+1] (if MLM)
                 self.token_pad_idx = kmeans_k 
                 self.token_mask_idx = kmeans_k + 1 # For MLM
                 vocab_size = kmeans_k + 2 # K + Pad + Mask
                 
                 self.src_embedding = nn.Embedding(num_embeddings=vocab_size, embedding_dim=embedding_dim, padding_idx=self.token_pad_idx)
                 self.src_embedding.to(device)
                 print(f"🧩 Input Type: TOKENS. Initialized Embedding Layer (Vocab={vocab_size}, Dim={embedding_dim}, Pad={self.token_pad_idx}, Mask={self.token_mask_idx})")
        self.model = self._init_model(config)
        self.model.to(device)
        
        # Load Pre-trained Weights if specified
        pretrained_path = config.get('model', {}).get('pretrained_checkpoint', None)
        if pretrained_path:
            self.load_pretrained(pretrained_path)
        
        # Optimizer & Scheduler
        lr = config.get('training', {}).get('lr', 0.001)
        weight_decay = config.get('training', {}).get('weight_decay', 1e-4)
        epochs = config.get('trainer', {}).get('epochs', 20)
        
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        
        self.scheduler = None
        self.scheduler_type = config.get('training', {}).get('scheduler', 'one_cycle')
        
        if self.scheduler_type == 'one_cycle' and steps_per_epoch:
            total_steps = epochs * steps_per_epoch
            self.scheduler = torch.optim.lr_scheduler.OneCycleLR(
                self.optimizer,
                max_lr=lr,
                total_steps=total_steps,
                pct_start=0.1,
                anneal_strategy='cos'
            )
        elif self.scheduler_type == 'plateau':
            patience = config.get('training', {}).get('scheduler_patience', 3)
            factor = config.get('training', {}).get('scheduler_factor', 0.5)
            self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode='min',
                factor=factor,
                patience=patience
            )
        elif self.scheduler_type == 'warmup_plateau':
            from utils.warmup_plateau import WarmupPlateauScheduler
            warmup_epochs = config.get('training', {}).get('warmup_epochs', 8)
            patience = config.get('training', {}).get('scheduler_patience', 3)
            factor = config.get('training', {}).get('scheduler_factor', 0.25) # Default 0.25 as requested
            
            self.scheduler = WarmupPlateauScheduler(
                self.optimizer,
                warmup_epochs=warmup_epochs,
                max_lr=lr, # The 'lr' variable holds the base/target LR
                initial_lr=lr / 100.0, # Start very small
                patience=patience,
                factor=factor,
                mode='min',
                verbose=True
            )
        
        # Loss & Metrics
        if self.mode == 'pretrain':
            self.criterion = nn.MSELoss()
        else:
            # User requested ability to toggle zero_infinity
            zero_inf = config.get('training', {}).get('zero_infinity', True)
            # Fix 11: Use dedicated blank_idx
            self.criterion_ctc = nn.CTCLoss(blank=self.ctc_blank_idx, zero_infinity=zero_inf)
            
            self.wer = WordErrorRate().to(device)
            self.cer = CharErrorRate().to(device)
            self.bleu = BLEUScore().to(device)
            
        # Unified Parameter Scheduler (NEW)
        from utils.scheduler import ParamScheduler
        self.param_scheduler = ParamScheduler(config)
        
        # AMP Scaler
        self.use_amp = config.get('training', {}).get('amp', False) and device == 'cuda'
        self.scaler = torch.amp.GradScaler('cuda', enabled=self.use_amp)
        
        # Anti-Blank Regularization & Label Smoothing
        self.anti_blank_weight = config.get('training', {}).get('anti_blank_weight', 0.0)
        self.label_smoothing = config.get('training', {}).get('label_smoothing', 0.0)
        
        if self.anti_blank_weight > 0:
            print(f"⚠️ Anti-Blank Regularization Enabled: Weight = {self.anti_blank_weight}")
            
        # Freeze Encoder (if requested)
        # -1 = Forever, >0 = Until epoch N
        self.freeze_encoder_epochs = config.get('training', {}).get('freeze_encoder_epochs', 0)
        
        if self.freeze_encoder_epochs != 0:
             self._set_encoder_frozen(True)
             
    def _set_encoder_frozen(self, frozen: bool):
        if not hasattr(self.model, 'encoder'):
            return

        print(f"❄️  Encoder Frozen: {frozen}")
        for param in self.model.encoder.parameters():
            param.requires_grad = not frozen
            
    def train_step(self, batch: Any, batch_idx: int = 0, accum_steps: int = 1) -> Dict[str, float]:
        self.model.train()
        metrics = {}
        
        # Zero grad at the start of accumulation cycle
        if batch_idx % accum_steps == 0:
            self.optimizer.zero_grad()
             
        # --- Unified Parameter Scheduling ---
        if hasattr(self, 'param_scheduler'):
             current_epoch = getattr(self, 'current_epoch', getattr(self.model, 'current_epoch', 0))
             
             # Schedule Masking Prob
             new_mask_prob = self.param_scheduler.get_value('token_masking_prob', current_epoch, self.config.get('training', {}).get('token_masking_prob', 0.0))
             # Update config for validation/etc
             self.config.setdefault('training', {})['token_masking_prob'] = new_mask_prob
             
             # Schedule CTC Weight
             new_ctc_weight = self.param_scheduler.get_value('ctc_weight', current_epoch, self.config.get('training', {}).get('ctc_weight', 0.0))
             self.ctc_weight = new_ctc_weight

        
        kps = batch['keypoints'].to(self.device)
        lengths = batch['lengths'].to(self.device)
        
        # --- Handle Tokenized Input ---
        video_tokens = batch.get('video_tokens')
        if video_tokens is not None and isinstance(video_tokens, torch.Tensor):
             video_tokens = video_tokens.to(self.device)
             
        # Check if we should use tokens
        if self.input_type == 'tokens':
             if hasattr(self, 'component_mode') and self.component_mode:
                 # --- Component Fusion ---
                 if not isinstance(video_tokens, dict):
                     # If we are in component mode but got a Tensor, it might be legacy or error in collate
                     # But collate_fn handles dicts now.
                     raise ValueError(f"Component Mode Expects Dict, got {type(video_tokens)}")
                 
                 embeddings_to_concat = []
                 
                 # Order must match total_concat_dim calculation: Hands(L), Hands(R), Face, Pose
                 
                 # 1. Hands Left
                 if 'hands_left' in video_tokens:
                     tokens = video_tokens['hands_left'].to(self.device).long() # (B, T, K_h)
                     hand_embs = self.comp_embeddings['hands']
                     for i, emb_layer in enumerate(hand_embs):
                         embeddings_to_concat.append(emb_layer(tokens[:, :, i]))
                         
                 # 2. Hands Right
                 if 'hands_right' in video_tokens:
                     tokens = video_tokens['hands_right'].to(self.device).long()
                     hand_embs = self.comp_embeddings['hands']
                     for i, emb_layer in enumerate(hand_embs):
                         embeddings_to_concat.append(emb_layer(tokens[:, :, i]))
                         
                 # 3. Face
                 if 'face' in video_tokens:
                     tokens = video_tokens['face'].to(self.device).long()
                     face_embs = self.comp_embeddings['face']
                     for i, emb_layer in enumerate(face_embs):
                         embeddings_to_concat.append(emb_layer(tokens[:, :, i]))
                         
                 # 4. Pose
                 if 'pose' in video_tokens:
                     tokens = video_tokens['pose'].to(self.device).long()
                     pose_embs = self.comp_embeddings['pose']
                     for i, emb_layer in enumerate(pose_embs):
                         embeddings_to_concat.append(emb_layer(tokens[:, :, i]))
                         
                 # Concat all
                 if not embeddings_to_concat:
                     raise ValueError(f"No components found in video_tokens matching config. Keys: {video_tokens.keys()}")
                 
                 concat_embeds = torch.cat(embeddings_to_concat, dim=-1)
                 
                 # Project
                 kps = self.multi_k_projection(concat_embeds)
                 
             elif hasattr(self, 'src_embeddings') and isinstance(self.src_embeddings, nn.ModuleList):
                 # --- Multi-K Embedding (Legacy Global) ---
                 # video_tokens shape: (B, T, Num_Ks)
                 if video_tokens.dim() != 3:
                     # Fallback if dataloader squashed it? Or if using single K but configured as list?
                     # Ideally should be 3D.
                     raise ValueError(f"Multi-K configured but video_tokens shape is {video_tokens.shape}, expected (B, T, Num_Ks)")
                 
                 embeddings_list = []
                 for i, emb_layer in enumerate(self.src_embeddings):
                     # Slice K-th column: (B, T)
                     tokens_k = video_tokens[:, :, i]
                     # Embed: (B, T, Embed_Dim)
                     # Note: input_tokens might be floating point if dataloader didn't cast?
                     # ASLDataset uses to_pylist -> Tensor default. Should be Long. To be safe:
                     tokens_k = tokens_k.long()
                     
                     embeddings_list.append(emb_layer(tokens_k))
                 
                 # Concat: (B, T, Num_Ks * Embed_Dim)
                 concat_embeds = torch.cat(embeddings_list, dim=-1)
                 
                 # Project: (B, T, Model_Dim)
                 kps = self.multi_k_projection(concat_embeds)
                 
             else:
                 # --- Single-K Embedding ---
                 if video_tokens.dim() == 3: video_tokens = video_tokens.squeeze(-1)
                 kps = self.src_embedding(video_tokens.long())

        
        # --- MLM Logic (Masked Language Modeling) ---
        if self.mode == 'pretrain_mlm' and self.input_type == 'tokens':
            # Create Targets (Original Tokens)
            labels = video_tokens.clone()
            
            # Create Mask
            # 1. Identify non-pad tokens
            src_mask = (video_tokens != self.token_pad_idx)
            
            # 2. Probability Mask (e.g. 15%)
            mask_prob = self.config.get('training', {}).get('token_masking_prob', 0.15)
            probability_matrix = torch.full(labels.shape, mask_prob, device=self.device)
            masked_indices = torch.bernoulli(probability_matrix).bool()
            
            # 3. Restrict mask to non-pad tokens
            masked_indices = masked_indices & src_mask
            
            # 4. Apply Mask to Input
            # 80% -> [MASK], 10% -> Random, 10% -> Original? 
            # For simplicity, let's start with pure [MASK] replacement (BERT style often does mixed)
            # Or just set input to MASK_ID
            
            # Create masked input
            masked_input = video_tokens.clone()
            masked_input[masked_indices] = self.token_mask_idx
            
            # 5. Set ignore_index (-100) for unmasked labels?
            # Standard BERT CrossEntropy ignores unmasked labels to focus gradient.
            labels[~masked_indices] = -100 # PyTorch CrossEntropy default ignore_index
            
            # 6. Forward Pass
            # Embed masked input
            kps_masked = self.src_embedding(masked_input)
            
            # Pass to model
            # Conformer returns (Batch, Time, Hidden) if using ConformerModel.forward
            outputs = self.model(kps_masked, lengths=lengths) 
            
            # If model output is (Batch, Classes), that's wrong for seq Pretraining.
            # ConformerModel usually has 'fc' layer at end -> (Batch, Time, Classes).
            # Let's check ConformerModel output shape. 
            # If it uses 'fc' inside forward, it projects to num_classes.
            # num_classes here is vocab_size.
            
            # outputs shape: (Batch, Time, Vocab)
            
            # 7. Compute Loss
            # Flatten
            outputs_flat = outputs.view(-1, self.vocab_size)
            labels_flat = labels.view(-1)
            
            loss = F.cross_entropy(outputs_flat, labels_flat, ignore_index=-100)
            
            # Custom Regularization
            # metrics = {} (Removed, initialized at top)
            reg_loss = self._calculate_custom_regularization()
            if reg_loss > 0:
                loss = loss + reg_loss
                metrics['loss_reg'] = reg_loss.item()
                
            metrics['loss'] = loss.item()
            
            # Log Predictions for Batch 0
            if batch_idx == 0:
                 preds = outputs.argmax(dim=-1) # (B, T)
                 metrics['preds'] = self.tokenizer.decode_batch(preds) if hasattr(self.tokenizer, 'decode_batch') else preds.tolist()
                 # For MLM targets are labels (-100 ignored). We should probably show original tokens?
                 # labels has -100 for unmasked.
                 # Let's decode labels but handle -100 (maybe map to <IGN>?)
                 # Actually simpler: just decode labels directly, -100 will crash lookup?
                 # If tokenizer, decoding might fail with -100.
                 # Replace -100 with PAD or special char for logging.
                 
                 # Better: use 'video_tokens' original? But that doesn't show what was masked.
                 # Let's just use raw lists for MLM or simple decode.
                 # If tokenizer is absent/dummy, lists are fine.
                 metrics['targets'] = labels.tolist()
            
            # Backprop
            if self.model.training:
                if self.use_amp:
                    self.scaler.scale(loss / accum_steps).backward()
                    if (batch_idx + 1) % accum_steps == 0:
                        self.scaler.unscale_(self.optimizer)
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.get('training', {}).get('grad_clip', 1.0))
                        self.scaler.step(self.optimizer)
                        self.scaler.update()
                        if self.scheduler and self.scheduler_type not in ['plateau', 'warmup_plateau']:
                             self.scheduler.step()
                else:
                    (loss / accum_steps).backward()
                    if (batch_idx + 1) % accum_steps == 0:
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.get('training', {}).get('grad_clip', 1.0))
                        self.optimizer.step()
                        if self.scheduler and self.scheduler_type not in ['plateau', 'warmup_plateau']:
                             self.scheduler.step()
            
            return metrics

        if self.mode == 'pretrain':
            targets = batch['target_keypoints'].to(self.device)
            mask = batch['mask'].to(self.device)
        elif self.architecture == 'seq2seq':
            # Seq2Seq Training (Teacher Forcing)
            token_ids = batch['token_ids'].to(self.device)
            token_lengths = batch['token_lengths'].to(self.device)
            
            # USE RESOLVED IDS (Consistency Fix)
            B = token_ids.size(0)
            BOS_ID = self.bos_id
            EOS_ID = self.eos_id
            PAD_ID = self.pad_id
            UNK_ID = self.unk_id

            # --- Construct Sequences per Sample ---
            # tgt_in: [BOS] + tokens (Padded)
            # tgt_out: tokens + [EOS] (Padded correctly)
            
            tgt_in = torch.full((B, token_ids.size(1) + 1), PAD_ID, dtype=torch.long, device=self.device)
            tgt_out = torch.full((B, token_ids.size(1) + 1), PAD_ID, dtype=torch.long, device=self.device)
            
            tgt_in[:, 0] = BOS_ID
            
            for i in range(B):
                L = token_lengths[i].item()
                raw_tokens = token_ids[i, :L].tolist()
                
                # Strip BOS, EOS, PAD to ensure clean sequence
                # This prevents [BOS, BOS, ... ] identity mapping
                clean_tokens = [t for t in raw_tokens if t not in [BOS_ID, EOS_ID, PAD_ID]]
                L_clean = len(clean_tokens)
                
                # tgt_in: [BOS, t1, t2, ... tL, PAD...]
                tgt_in[i, 1:1+L_clean] = torch.tensor(clean_tokens, device=self.device, dtype=torch.long)
                
                # tgt_out: [t1, t2, ... tL, EOS, PAD...]
                tgt_out[i, 0:L_clean] = torch.tensor(clean_tokens, device=self.device, dtype=torch.long)
                tgt_out[i, L_clean] = EOS_ID # EOS immediately after last token

            # --- Input Token Masking (Posterior Collapse Fix) ---
            # Randomly replace input tokens with UNK to force decoder to look at encoder
            masking_prob = self.config.get('training', {}).get('token_masking_prob', 0.0)
            if masking_prob > 0:
                # Create mask: 1 = keep, 0 = mask
                # Don't mask BOS (col 0) or PAD based on Mask
                mask_noise = torch.rand_like(tgt_in, dtype=torch.float) < masking_prob
                
                # Exclude BOS
                mask_noise[:, 0] = False
                # Exclude PAD (Explicit check)
                is_pad = (tgt_in == PAD_ID)
                mask_noise = mask_noise & (~is_pad)
                
                # Apply Mask (Replace with UNK)
                masked_in_clone = tgt_in.clone()
                masked_in_clone[mask_noise] = UNK_ID
                tgt_in = masked_in_clone

            # --- Scheduled Sampling Ratio ---
            teacher_forcing_ratio = 1.0
            scheduled_sampling = self.config.get('training', {}).get('scheduled_sampling', False)
            if scheduled_sampling:
                # Linear Decay: 1.0 -> 0.7 over N epochs (e.g., 30)
                # Or just basic linear decay: 1.0 - (epoch * decay_rate)
                # User requested 1.0 -> 0.7. Let's assume over 30 epochs.
                decay_start_epoch = self.config.get('training', {}).get('ss_start_epoch', 5)
                decay_end_epoch = self.config.get('training', {}).get('ss_end_epoch', 35)
                min_ratio = self.config.get('training', {}).get('ss_min_ratio', 0.7)
                
                current_epoch = getattr(self.model, 'current_epoch', 0)
                
                if current_epoch >= decay_start_epoch:
                    progress = min(1.0, (current_epoch - decay_start_epoch) / (decay_end_epoch - decay_start_epoch))
                    teacher_forcing_ratio = 1.0 - (progress * (1.0 - min_ratio))
            
            self.last_teacher_forcing_ratio = teacher_forcing_ratio
            
            # Masks
            tgt_pad_mask = (tgt_in == PAD_ID) # Use PAD_ID explicitly
            L_seq = tgt_in.size(1)
            tgt_mask = nn.Transformer.generate_square_subsequent_mask(L_seq, device=self.device)
            
        else:
            # Standard CTC
            targets = batch['token_ids'].to(self.device)
            target_lengths = batch['token_lengths'].to(self.device)
        

        # Fix 1: Robust AMP & Scaler Usage
        device_type = 'cuda' if 'cuda' in str(self.device).lower() else 'cpu'
        with torch.amp.autocast(device_type=device_type, enabled=self.use_amp):
            if self.architecture == 'seq2seq':
                 # Forward (Returns both logits and encoder_memory)
                 logits, encoder_memory = self.model(kps, lengths, tgt_in, tgt_mask=tgt_mask, tgt_pad_mask=tgt_pad_mask, teacher_forcing_ratio=teacher_forcing_ratio)
                 
                 # 1. Cross Entropy Loss (Decoder)
                 # Fix 4: Use reshape() instead of view() for safety with non-contiguous tensors
                 logits_flat = logits.reshape(-1, self.vocab_size)
                 tgt_out_flat = tgt_out.reshape(-1)
                 
                 # Fix 2: Explicit Ignore Index in Loss
                 loss_ce = F.cross_entropy(logits_flat, tgt_out_flat, ignore_index=PAD_ID, label_smoothing=self.label_smoothing)
                 
                 # Fix 6: Ensure last_ce is logged
                 self.last_ce = loss_ce.item()
                 
                 # 2. Hybrid CTC Loss (Encoder)
                 loss_ctc = torch.tensor(0.0, device=self.device)
                 
                 # Use dynamic weight from scheduler (set at start of train_step)
                 ctc_weight = getattr(self, 'ctc_weight', self.config.get('training', {}).get('ctc_weight', 0.0))
                 
                 if ctc_weight > 0 and hasattr(self.model, 'ctc_head'):
                     # Project Encoder Memory -> Vocab
                     # encoder_memory: (B, T_vid, Hidden)
                     ctc_logits = self.model.ctc_head(encoder_memory) # (B, T_vid, Vocab)
                     
                     # CTCLoss expects (T, B, Vocab)
                     ctc_logits = ctc_logits.permute(1, 0, 2)
                     
                     # Fix 5: CTC Loss in FP32 to prevent NaNs
                     # Cast to float() before log_softmax
                     ctc_log_probs = F.log_softmax(ctc_logits.float(), dim=2)
                     
                     # Targets for CTC = token_ids (No BOS/EOS usually needed? Or just raw tokens. Standard CTC uses raw tokens.)
                     # We reuse 'token_ids' from batch which is raw tokens without BOS/EOS
                     ctc_targets = batch['token_ids'].to(self.device).long()
                     ctc_target_lengths = batch['token_lengths'].to(self.device).long()
                     
                     # Fix 10: Use Subsampled Lengths
                     if hasattr(self.model, 'get_encoder_output_lengths'):
                         ctc_lengths = self.model.get_encoder_output_lengths(lengths)
                     elif hasattr(self.model, 'get_output_lengths'):
                         ctc_lengths = self.model.get_output_lengths(lengths)
                     else:
                         ctc_lengths = lengths

                     loss_ctc = self.criterion_ctc(ctc_log_probs, ctc_targets, ctc_lengths, ctc_target_lengths)
                 
                 # Total Loss
                 loss = loss_ce + (ctc_weight * loss_ctc)
                 
                 # Logging
                 self.last_ce = loss_ce.item()
                 if ctc_weight > 0:
                     self.last_ctc = loss_ctc.item()
                 else:
                     if hasattr(self, 'last_ctc'): del self.last_ctc # Cleanup if weight drops to 0

                 # Log Predictions for Batch 0 (Seq2Seq)
                 if batch_idx == 0:
                     preds = logits.argmax(dim=-1) # (B, T_out)
                     # targets is tgt_out (Tokens + EOS)
                     if hasattr(self.tokenizer, 'decode_batch'):
                          metrics['preds'] = self.tokenizer.decode_batch(preds.tolist())
                          metrics['targets'] = self.tokenizer.decode_batch(tgt_out.tolist())
                     else:
                          metrics['preds'] = preds.tolist()
                          metrics['targets'] = tgt_out.tolist()
                  
            elif self.architecture == 'seq2seq_llm':
                 # --- LLM Causal Loss ---
                 token_ids = batch['token_ids'].to(self.device)
                 token_lengths = batch['token_lengths'].to(self.device)
                 
                 # Forward calculates loss internally
                 outputs = self.model(kps, lengths=lengths, token_ids=token_ids, token_lengths=token_lengths)
                 loss = outputs['loss']
                 self.last_ce = loss.item()

            elif self.architecture == 'clip':
                 # --- Contrastive Loss (InfoNCE) ---
                 # Get raw text
                 texts = batch['texts']
                 
                 # Tokenize on the fly
                 # We assume batch is small enough
                 inputs = self.clip_tokenizer(texts, padding=True, truncation=True, return_tensors='pt').to(self.device)
                 input_ids = inputs['input_ids']
                 attention_mask = inputs['attention_mask']
                 
                 # Forward
                 # video_features, text_features, logit_scale
                 v_feats, t_feats, logit_scale = self.model(kps, lengths, input_ids, attention_mask)
                 
                 # Calculate Sim Matrix
                 logits_per_image = logit_scale * v_feats @ t_feats.t()
                 logits_per_text = logits_per_image.t()
                 
                 # Labels = Diagonal
                 B = v_feats.size(0)
                 labels = torch.arange(B, device=self.device)
                 
                 loss_i = F.cross_entropy(logits_per_image, labels)
                 loss_t = F.cross_entropy(logits_per_text, labels)
                 
                 loss = (loss_i + loss_t) / 2
                 self.last_ce = loss.item()
            
            else:
                outputs = self.model(kps, lengths)
                
                if self.mode == 'pretrain':
                    # ... existing pretrain logic ...
                    error = (outputs - targets) ** 2
                    mask_expanded = mask.unsqueeze(-1)
                    masked_error = error * mask_expanded
                    sum_error = masked_error.sum()
                    count = mask_expanded.sum() * outputs.shape[-1]
                    loss = sum_error / (count + 1e-6)
                    
                else:
                    # CTC
                    outputs = outputs.permute(1, 0, 2)
                    log_probs = nn.functional.log_softmax(outputs, dim=2)
                    loss = self.criterion_ctc(log_probs, targets, lengths, target_lengths)
                    
                    if self.anti_blank_weight > 0:
                        probs = log_probs.exp()
                        blank_probs = probs[:, :, self.blank_idx]
                        penalty = blank_probs.mean()
                        loss = loss + (self.anti_blank_weight * penalty)
                        self.last_blank_prob = penalty.item()
                        
                    # Log Predictions for Batch 0 (CTC)
                    if batch_idx == 0:
                        # output is (B, T, V)? No, outputs was permuted to (T, B, V) then log_probs
                        # log_probs is (T, B, V). Argmax -> (T, B). Permute -> (B, T)
                        raw_preds = log_probs.argmax(dim=2).permute(1, 0) # (B, T)
                        
                        # Apply CTC Greedy Decoding (Collapse Repeats & Remove Blanks)
                        decoded_preds = self._ctc_greedy_decode(raw_preds)
                        
                        if hasattr(self.tokenizer, 'decode_batch'):
                             metrics['preds'] = self.tokenizer.decode_batch(decoded_preds)
                             metrics['targets'] = self.tokenizer.decode_batch(targets.tolist())
                        else:
                             metrics['preds'] = decoded_preds
                             metrics['targets'] = targets.tolist()
            
        
        # Custom Regularization (Global)
        reg_loss = self._calculate_custom_regularization()
        if reg_loss > 0:
             loss = loss + reg_loss
             # Check if metrics exists (it might not if we came from non-MLM block which didn't init it properly or returned early? 
             # Wait, usually metrics is created at end.
             # Actually, non-MLM blocks assign 'loss' variable but don't create 'metrics' dict until line 508.
             # So we modify 'loss' here.
             
        # Scale loss for accumulation
        loss = loss / accum_steps
        
        # Fix 1: Robust AMP & Scaler Usage (Backward)
        if self.use_amp:
            self.scaler.scale(loss).backward()
        else:
            loss.backward()
        
        metrics['loss'] = loss.item() * accum_steps
        if reg_loss > 0:
             metrics['loss_reg'] = reg_loss.item()
        
        # Step Optimizer only at end of accumulation cycle
        if (batch_idx + 1) % accum_steps == 0:
            if self.use_amp:
                self.scaler.unscale_(self.optimizer)
            
            # Log Grad Norm
            grad_clip_val = self.config.get('training', {}).get('grad_clip', 1.0)
            grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=grad_clip_val)
            metrics['grad_norm'] = grad_norm.item()
            
            if self.use_amp:
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                self.optimizer.step()
            
            if self.scheduler and self.scheduler_type not in ['plateau', 'warmup_plateau']:
                try:
                    self.scheduler.step()
                except ValueError:
                    pass
        
        if hasattr(self, 'last_blank_prob'):
            metrics['blank_prob'] = self.last_blank_prob
            
        # Log Scheduled Parameters
        if hasattr(self, 'config'):
            training_conf = self.config.get('training', {})
            # Log these as "Param/..." in tensorboard via Engine or here?
            # Engine usually logs logs['metrics'] -> 'Train/Loss', etc.
            # If we want 'Param/X', we might need to modify Engine or use a hack.
            # Hack: Prefix with 'Param/' and hope Engine handles slashes or just Logs 'Train/Param/...'
            # Let's try simple names, Engine usually prefixes with 'Train/'
            metrics['Param/mask_prob'] = training_conf.get('token_masking_prob', 0.0)
            metrics['Param/ctc_weight'] = getattr(self, 'ctc_weight', training_conf.get('ctc_weight', 0.0))
            metrics['Param/lr'] = self.optimizer.param_groups[0]['lr']
            metrics['Param/scheduled_sampling'] = getattr(self, 'last_teacher_forcing_ratio', 1.0)
            
            if hasattr(self, 'last_ctc'):
                 metrics['Loss/CTC'] = self.last_ctc
            metrics['Loss/CE'] = getattr(self, 'last_ce', 0.0)

            
        return metrics

    def _ctc_greedy_decode(self, log_probs_or_preds):
        """
        Decodes CTC output by collapsing repeats and removing blanks.
        Input: (B, T) - Integer Indices (Argmax result)
        Output: List[List[int]] - Decoded sequences
        """
        # Ensure it's a list or numpy array
        if isinstance(log_probs_or_preds, torch.Tensor):
            preds = log_probs_or_preds.tolist()
        else:
            preds = log_probs_or_preds
            
        decoded_batch = []
        for sequence in preds:
            decoded = []
            prev_token = -1
            for token in sequence:
                if token != prev_token:
                    # Fix 11: Dedupe based on new ctc_blank_idx
                    if token != self.ctc_blank_idx:
                        decoded.append(token)
                prev_token = token
            decoded_batch.append(decoded)
            
        return decoded_batch

    def on_epoch_end(self, metrics: Dict[str, float]):
        """
        Called at the end of each epoch.
        Used for ReduceLROnPlateau and Unfreezing.
        """
        # Scheduler Step
        if self.scheduler and self.scheduler_type in ['plateau', 'warmup_plateau']:
            val_loss = metrics.get('val_loss')
            if val_loss is not None:
                self.scheduler.step(val_loss)
                
        # Unfreeze Logic
        if self.freeze_encoder_epochs > 0:
            # Check if we just finished the epoch BEFORE the unfreeze target? 
            # Or if we just finished the target epoch?
            # Usually "freeze for 5 epochs" means unfreeze at start of epoch 6 (index 5).
            # self.current_epoch is 0-indexed.
            # If freeze=5, we want to unfreeze when epoch=5 is about to start? 
            # Engine sets current_epoch at START of loop. 
            # on_epoch_end is called at END of loop.
            # So if we are at end of epoch 4 (5th epoch), next is 5.
            
            # Let's rely on checking at start of epoch? No, on_epoch_end is fine.
            # If freeze=5. Run 0,1,2,3,4 (frozen). End of 4 -> Unfreeze. Start 5 (unfrozen).
            current_epoch = getattr(self.model, 'current_epoch', -1)
            
            if current_epoch + 1 == self.freeze_encoder_epochs:
                 print(f"🔥 Unfreezing Encoder at end of Epoch {current_epoch}!")
                 self._set_encoder_frozen(False)

    def _calculate_custom_regularization(self):
        """
        Penalizes weights that are too small (< 0.1) or too large (> 0.9).
        Encourages magnitude to be in [0.1, 0.9].
        """
        reg_weight = self.config.get('training', {}).get('custom_weight_regularization', 0.0)
        if reg_weight <= 0:
            return 0.0
            
        loss = 0.0
        lower_bound = 0.1
        upper_bound = 0.9
        
        for name, param in self.model.named_parameters():
            # Skip biases and usually LayerNorm/BatchNorm weights (1D)
            if len(param.shape) < 2 or 'bias' in name:
                continue
                
            # Range Penalty: ReLU(Min - |w|) + ReLU(|w| - Max)
            w_abs = param.abs()
            
            # Penalize too small
            too_small = F.relu(lower_bound - w_abs)
            
            # Penalize too large
            too_large = F.relu(w_abs - upper_bound)
            
            loss = loss + (too_small + too_large).sum()
            
        return loss * reg_weight

    def val_step(self, batch: Any, compute_metrics: bool = True) -> Dict[str, float]:
        self.model.eval()
        
        kps = batch['keypoints'].to(self.device)
        lengths = batch['lengths'].to(self.device)
        
        # --- Handle Tokenized Input ---
        video_tokens = batch.get('video_tokens')
        if video_tokens is not None and isinstance(video_tokens, torch.Tensor):
             video_tokens = video_tokens.to(self.device)
             
        # Check if we should use tokens
        if self.input_type == 'tokens':
             if video_tokens is not None:
                 is_valid_input = False
                 if isinstance(video_tokens, dict):
                     is_valid_input = True
                 elif isinstance(video_tokens, torch.Tensor) and video_tokens.numel() > 1:
                     is_valid_input = True
                     
                 if is_valid_input:
                  if self.mode == 'pretrain_mlm':
                      # Fix 3: MLM Dict Input Crash
                      if isinstance(video_tokens, dict):
                          return {}
                      
                      # --- MLM Validation ---
                      # 1. Create Targets
                      labels = video_tokens.clone()
                      
                      # 2. Deterministic Mask for Validation? 
                      # Or random? Random is fine for streaming validation usually, prevents overfitting to specific mask.
                      # Use same prob as training
                      mask_prob = self.config.get('training', {}).get('token_masking_prob', 0.15)
                      
                      src_mask = (video_tokens != self.token_pad_idx)
                      probability_matrix = torch.full(labels.shape, mask_prob, device=self.device)
                      masked_indices = torch.bernoulli(probability_matrix).bool() & src_mask
                      
                      # Apply mask
                      masked_input = video_tokens.clone()
                      masked_input[masked_indices] = self.token_mask_idx
                      
                      labels[~masked_indices] = -100 # Ignore unmasked
                      
                  # Embed Tokens -> (B, T, D) for other modes (seq2seq, etc)
                  if hasattr(self, 'component_mode') and self.component_mode:
                      # --- Component Fusion (Validation) ---
                      if not isinstance(video_tokens, dict):
                          # Fallback?
                          pass 
                      else:
                          embeddings_to_concat = []
                          # 1. Hands Left
                          if 'hands_left' in video_tokens:
                              tokens = video_tokens['hands_left'].to(self.device).long()
                              for i, emb_layer in enumerate(self.comp_embeddings['hands']):
                                  embeddings_to_concat.append(emb_layer(tokens[:, :, i]))
                          # 2. Hands Right
                          if 'hands_right' in video_tokens:
                              tokens = video_tokens['hands_right'].to(self.device).long()
                              for i, emb_layer in enumerate(self.comp_embeddings['hands']):
                                  embeddings_to_concat.append(emb_layer(tokens[:, :, i]))
                          # 3. Face
                          if 'face' in video_tokens:
                              tokens = video_tokens['face'].to(self.device).long()
                              for i, emb_layer in enumerate(self.comp_embeddings['face']):
                                  embeddings_to_concat.append(emb_layer(tokens[:, :, i]))
                          # 4. Pose
                          if 'pose' in video_tokens:
                              tokens = video_tokens['pose'].to(self.device).long()
                              for i, emb_layer in enumerate(self.comp_embeddings['pose']):
                                  embeddings_to_concat.append(emb_layer(tokens[:, :, i]))
                                  
                          concat_embeds = torch.cat(embeddings_to_concat, dim=-1)
                          kps = self.multi_k_projection(concat_embeds)
                          
                  elif hasattr(self, 'src_embeddings') and isinstance(self.src_embeddings, nn.ModuleList):
                      # --- Multi-K Embedding ---
                      if video_tokens.dim() != 3:
                          raise ValueError(f"Multi-K configured but video_tokens shape is {video_tokens.shape}, expected (B, T, Num_Ks)")
                      
                      embeddings_list = []
                      for i, emb_layer in enumerate(self.src_embeddings):
                          tokens_k = video_tokens[:, :, i].long()
                          embeddings_list.append(emb_layer(tokens_k))
                      concat_embeds = torch.cat(embeddings_list, dim=-1)
                      kps = self.multi_k_projection(concat_embeds)
                  else:
                      # --- Single-K Embedding ---
                      if video_tokens.dim() == 3: video_tokens = video_tokens.squeeze(-1)
                      kps = self.src_embedding(video_tokens.long())
                      
                      # Accuracy (on masked items only)
                      # preds = outputs.argmax(dim=-1)
                      # mask_bool = (labels != -100)
                      # correct = (preds == labels) & mask_bool
                      # acc = correct.sum() / mask_bool.sum()
                      
                      # But wait, masked_indices matches labels != -100
                      preds_flat = outputs_flat.argmax(dim=-1)
                      mask_bool_flat = (labels_flat != -100)
                      
                      if mask_bool_flat.sum() > 0:
                          correct = (preds_flat[mask_bool_flat] == labels_flat[mask_bool_flat]).sum()
                          total = mask_bool_flat.sum()
                          val_acc = correct / total
                      else:
                          val_acc = 0.0
                          
                      return {
                          "val_loss": val_loss.item(),
                          "val_acc": val_acc.item()
                      }

                  # Embed Tokens -> (B, T, D) for other modes (seq2seq, etc)
                  if hasattr(self, 'component_mode') and self.component_mode:
                        # Already handled above in Component Fusion Block
                        pass
                  elif hasattr(self, 'src_embeddings') and isinstance(self.src_embeddings, nn.ModuleList):
                      # --- Multi-K Embedding ---
                      if video_tokens.dim() != 3:
                          raise ValueError(f"Multi-K configured but video_tokens shape is {video_tokens.shape}, expected (B, T, Num_Ks)")
                      
                      embeddings_list = []
                      for i, emb_layer in enumerate(self.src_embeddings):
                          tokens_k = video_tokens[:, :, i]
                          tokens_k = tokens_k.long()
                          embeddings_list.append(emb_layer(tokens_k))
                      
                      concat_embeds = torch.cat(embeddings_list, dim=-1)
                      kps = self.multi_k_projection(concat_embeds)
                  else:
                      # --- Single-K Embedding ---
                      if isinstance(video_tokens, torch.Tensor) and video_tokens.dim() == 3: video_tokens = video_tokens.squeeze(-1)
                      if isinstance(video_tokens, torch.Tensor):
                           kps = self.src_embedding(video_tokens.long())
        
        metrics = {}
        
        with torch.no_grad():
            if self.architecture == 'seq2seq':
                 # 1. Validation Loss (Teacher Forcing) - Matching Training Objective
                 token_ids = batch['token_ids'].to(self.device)
                 token_lengths = batch['token_lengths'].to(self.device)
                 
                 # USE RESOLVED IDS (Consistency Fix)
                 B = token_ids.size(0)
                 BOS_ID = self.bos_id
                 EOS_ID = self.eos_id
                 PAD_ID = self.pad_id
                 UNK_ID = self.unk_id

                 # --- Construct Sequences per Sample ---
                 tgt_in = torch.full((B, token_ids.size(1) + 1), PAD_ID, dtype=torch.long, device=self.device)
                 tgt_out = torch.full((B, token_ids.size(1) + 1), PAD_ID, dtype=torch.long, device=self.device)
                 
                 tgt_in[:, 0] = BOS_ID
                 
                 for i in range(B):
                     L = token_lengths[i].item()
                     raw_tokens = token_ids[i, :L].tolist()

                     # Strip BOS, EOS, PAD for clean sequence validation
                     clean_tokens = [t for t in raw_tokens if t not in [BOS_ID, EOS_ID, PAD_ID]]
                     L_clean = len(clean_tokens)

                     # tgt_in: [BOS, t1, t2, ... tL, PAD...]
                     tgt_in[i, 1:1+L_clean] = torch.tensor(clean_tokens, device=self.device, dtype=torch.long)
                     
                     # tgt_out: [t1, t2, ... tL, EOS, PAD...]
                     tgt_out[i, 0:L_clean] = torch.tensor(clean_tokens, device=self.device, dtype=torch.long)
                     tgt_out[i, L_clean] = EOS_ID # EOS immediately after last token
                 
                 tgt_pad_mask = (tgt_in == PAD_ID)
                 L_seq = tgt_in.size(1)
                 tgt_mask = nn.Transformer.generate_square_subsequent_mask(L_seq, device=self.device)
                 
                 logits, encoder_memory = self.model(kps, lengths, tgt_in, tgt_mask=tgt_mask, tgt_pad_mask=tgt_pad_mask)
                 
                 logits_flat = logits.reshape(-1, self.vocab_size)
                 tgt_out_flat = tgt_out.reshape(-1)
                 
                 # Fix 2 & 11: Explicit Ignore Index in Loss (Use PAD_ID, not CTC Blank)
                 val_loss_ce = F.cross_entropy(logits_flat, tgt_out_flat, ignore_index=PAD_ID, label_smoothing=self.label_smoothing)
                 metrics['Loss/Val_CE'] = val_loss_ce.item()
                 
                 # CTC Validation Loss
                 ctc_weight = getattr(self, 'ctc_weight', self.config.get('training', {}).get('ctc_weight', 0.0))
                 if ctc_weight > 0 and hasattr(self.model, 'ctc_head'):
                     ctc_logits = self.model.ctc_head(encoder_memory)
                     ctc_logits = ctc_logits.permute(1, 0, 2)
                     # Fix 5: CTC Loss in FP32
                     ctc_log_probs = F.log_softmax(ctc_logits.float(), dim=2)
                     
                     ctc_targets = batch['token_ids'].to(self.device).long()
                     ctc_target_lengths = batch['token_lengths'].to(self.device).long()
                     
                     # Fix 10: Use Subsampled Lengths
                     if hasattr(self.model, 'get_encoder_output_lengths'):
                         ctc_lengths = self.model.get_encoder_output_lengths(lengths)
                     elif hasattr(self.model, 'get_output_lengths'):
                         ctc_lengths = self.model.get_output_lengths(lengths)
                     else:
                         ctc_lengths = lengths
                     
                     val_loss_ctc = self.criterion_ctc(ctc_log_probs, ctc_targets, ctc_lengths, ctc_target_lengths)
                     metrics['Loss/Val_CTC'] = val_loss_ctc.item()
                     
                     # Combined Val Loss
                     metrics['val_loss'] = val_loss_ce.item() + (ctc_weight * val_loss_ctc.item())
                 else:
                     metrics['val_loss'] = val_loss_ce.item()

                 # 2. Greedy Generation (For WER/BLEU)
                 if compute_metrics:
                     generated_ids = self.model.generate(kps, lengths, BOS_ID, EOS_ID)
                     
                     decoded_preds = []
                     texts = batch['texts']
                     
                     for i in range(generated_ids.size(0)):
                         ids = generated_ids[i].tolist()
                         if EOS_ID in ids: ids = ids[:ids.index(EOS_ID)]
                         if ids and ids[0] == BOS_ID: ids = ids[1:]
                         decoded_preds.append(self.tokenizer.decode(ids))
                     
                     try:
                        metrics['val_wer'] = self.wer(decoded_preds, texts).item()
                        metrics['val_bleu'] = self.bleu(decoded_preds, [[t] for t in texts]).item()
                     except Exception:
                        metrics['val_wer'] = 1.0
                        metrics['val_bleu'] = 0.0
                        
                     metrics['preds'] = decoded_preds
                     metrics['targets'] = texts
            
            elif self.architecture == 'seq2seq_llm':
                # Validation for LLM
                token_ids = batch['token_ids'].to(self.device)
                token_lengths = batch['token_lengths'].to(self.device)
                
                # Forward with labels calculates loss
                outputs = self.model(kps, lengths=lengths, token_ids=token_ids, token_lengths=token_lengths)
                metrics['val_loss'] = outputs['loss'].item()
                
                # Generation for WER/BLEU
                if compute_metrics:
                    BOS_ID = self.tokenizer.token_to_id("[CLS]") or self.tokenizer.token_to_id("<bos>") or 1 
                    EOS_ID = self.tokenizer.token_to_id("[SEP]") or self.tokenizer.token_to_id("<eos>") or 2
                    
                    # Careful: AutoTokenizer might use different special tokens
                    # If self.tokenizer is AutoTokenizer, use its attributes
                    if hasattr(self.tokenizer, 'bos_token_id') and self.tokenizer.bos_token_id is not None:
                        BOS_ID = self.tokenizer.bos_token_id
                    if hasattr(self.tokenizer, 'eos_token_id') and self.tokenizer.eos_token_id is not None:
                        EOS_ID = self.tokenizer.eos_token_id
                        
                    generated_ids = self.model.generate(kps, lengths, BOS_ID, EOS_ID, max_len=50) # (B, T_gen)
                    
                    decoded_preds = []
                    texts = batch['texts']
                    
                    for i in range(generated_ids.size(0)):
                        ids = generated_ids[i].tolist()
                        # Strip BOS if present
                        if ids and ids[0] == BOS_ID: ids = ids[1:]
                        # Truncate at EOS
                        if EOS_ID in ids: ids = ids[:ids.index(EOS_ID)]
                        
                        decoded_preds.append(self.tokenizer.decode(ids, skip_special_tokens=True))
                        
                    metrics['preds'] = decoded_preds
                    metrics['targets'] = texts
                    
                    try:
                        metrics['val_wer'] = self.wer(decoded_preds, texts).item()
                        metrics['val_bleu'] = self.bleu(decoded_preds, [[t] for t in texts]).item()
                    except Exception:
                        metrics['val_wer'] = 1.0
                        metrics['val_bleu'] = 0.0
                
            elif self.architecture == 'clip':
                 # Validation for CLIP
                 texts = batch['texts']
                 # Ensure we have valid texts
                 if not texts or all(not t for t in texts):
                     metrics['val_loss'] = 0.0
                     return metrics
                     
                 inputs = self.clip_tokenizer(texts, padding=True, truncation=True, return_tensors='pt').to(self.device)
                 
                 v_feats, t_feats, logit_scale = self.model(kps, lengths, inputs['input_ids'], inputs['attention_mask'])
                 
                 logits_per_image = logit_scale * v_feats @ t_feats.t()
                 logits_per_text = logits_per_image.t()
                 
                 B = v_feats.size(0)
                 labels = torch.arange(B, device=self.device)
                 
                 loss_i = F.cross_entropy(logits_per_image, labels)
                 loss_t = F.cross_entropy(logits_per_text, labels)
                 
                 metrics['val_loss'] = ((loss_i + loss_t) / 2).item()
                 
                 # Accuracy
                 preds = logits_per_image.argmax(dim=1)
                 acc = (preds == labels).float().mean()
                 metrics['val_acc'] = acc.item()

            elif self.mode == 'pretrain':
                targets = batch['target_keypoints'].to(self.device)
                outputs = self.model(kps, lengths)
                if not hasattr(self.model, 'ctc_head'):
                     raise ValueError("CTC Weight > 0 but model has no ctc_head")
                
                # Fix 10: Use Correct Subsampled Lengths for CTC
                if hasattr(self.model, 'get_encoder_output_lengths'):
                    ctc_lengths = self.model.get_encoder_output_lengths(lengths)
                elif hasattr(self.model, 'get_output_lengths'):
                    ctc_lengths = self.model.get_output_lengths(lengths)
                else:
                    ctc_lengths = lengths
                
                # CTC Target Prep
                ctc_targets = batch['token_ids'].to(self.device).long()
                ctc_target_lengths = batch['token_lengths'].to(self.device).long()
                
                # Forward CTC
                # Assuming `outputs` from self.model(kps, lengths) contains the encoder_memory
                # If not, this needs to be adjusted based on the model's output structure.
                # For now, assuming outputs is the encoder_memory or has an attribute for it.
                encoder_memory = outputs # This might need adjustment based on actual model output
                ctc_logits = self.model.ctc_head(encoder_memory) # (B, T_sub, Vocab)
                ctc_logits = ctc_logits.permute(1, 0, 2) # (T, B, V)
                
                # Fix 5: FP32 Stability
                ctc_log_probs = F.log_softmax(ctc_logits.float(), dim=2)
                
                loss_ctc = self.criterion_ctc(ctc_log_probs, ctc_targets, ctc_lengths, ctc_target_lengths)
                
                # The original pretrain block had a `loss` calculation.
                # If pretrain is solely CTC, then loss_ctc is the main loss.
                # If it's a multi-task pretrain, then loss_ctc needs to be combined.
                # For now, assuming loss_ctc is the primary loss for this pretrain mode.
                loss = loss_ctc # Assigning loss_ctc to loss for consistency with metrics['val_loss']
                
                decoded_preds = self._decode_batch(ctc_log_probs) # Use ctc_log_probs for decoding
                
                metrics['val_loss'] = loss.item()
                try:
                    metrics['val_wer'] = self.wer(decoded_preds, texts).item()
                    metrics['val_cer'] = self.cer(decoded_preds, texts).item()
                    metrics['val_bleu'] = self.bleu(decoded_preds, [[t] for t in texts]).item()
                    
                    # Add BLEU-1 for Spotting (Unigram Precision)
                    if not hasattr(self, 'bleu_1'):
                         self.bleu_1 = BLEUScore(n_gram=1).to(self.device)
                    metrics['val_bleu_1'] = self.bleu_1(decoded_preds, [[t] for t in texts]).item()
                except Exception:
                     pass
                
                metrics['preds'] = decoded_preds
                metrics['targets'] = texts
            

            
        return metrics

    def save(self, path: str, epoch: int, global_step: int, best_val_loss: float = None):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        checkpoint = {
            'epoch': epoch,
            'global_step': global_step,
            'model_state_dict': self.model.get_checkpoint_state_dict() if hasattr(self.model, 'get_checkpoint_state_dict') else self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'config': self.config,
            'best_val_loss': best_val_loss
        }
        if self.scheduler:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()
            
        torch.save(checkpoint, path)

    def load(self, path: str) -> Dict[str, Any]:
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        
        if hasattr(self.model, 'load_checkpoint_state_dict'):
            # Custom loading (e.g. for partially frozen models)
            self.model.load_checkpoint_state_dict(checkpoint['model_state_dict'])
        else:
            missing, unexpected = self.model.load_state_dict(checkpoint['model_state_dict'], strict=False)
            if missing:
                print(f"⚠️ Warning: Missing keys in checkpoint: {len(missing)} keys (e.g., {missing[:3]})")
            if unexpected:
                print(f"⚠️ Warning: Unexpected keys in checkpoint: {len(unexpected)} keys (e.g., {unexpected[:3]})")
            
        if 'optimizer_state_dict' in checkpoint:
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if self.scheduler and 'scheduler_state_dict' in checkpoint:
            if self.config.get('trainer', {}).get('reset_scheduler', False):
                print("♻️  Config 'reset_scheduler' is True: Ignoring checkpoint scheduler state. Starting fresh.")
                # We do NOT load state dict. The scheduler remains initialized as fresh (from _init_scheduler).
            else:
                try:
                    self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
                except Exception as e:
                     print(f"⚠️ Failed to load scheduler state: {e}. Starting fresh.")
            
        val_loss = checkpoint.get('best_val_loss', float('inf'))
        epoch = checkpoint.get('epoch', 0)
        
        # Correct Freeze/Unfreeze State based on Epoch
        if self.freeze_encoder_epochs > 0:
            if epoch >= self.freeze_encoder_epochs:
                print(f"🔥 Resuming at Epoch {epoch} >= {self.freeze_encoder_epochs}: Unfreezing Encoder!")
                self._set_encoder_frozen(False)
            else:
                 print(f"❄️  Resuming at Epoch {epoch} < {self.freeze_encoder_epochs}: Keeping Encoder Frozen.")
                 
        return {
            'epoch': epoch,
            'global_step': checkpoint.get('global_step', 0),
            'best_val_loss': val_loss
        }
        
    def load_pretrained(self, path: str = None):
        """
        Loads encoder weights from a pre-trained checkpoint.
        Supports direct path OR dynamic resolution via config.
        """
        if path is None:
            # Dynamic Resolution
            run_id = self.config.get('model', {}).get('pretrained_run_id') # e.g. "2_signclip_E_reg" or just "2" or substring
            ckpt_type = self.config.get('model', {}).get('pretrained_ckpt_type', 'best') # 'best', 'last'
            
            if not run_id:
                print("No 'pretrained_checkpoint' or 'pretrained_run_id' specified. Skipping load.")
                return

            # Search in reports/runs
            runs_dir = Path("tools/universal-ml/reports/runs")
            if not runs_dir.exists():
                print(f"⚠️ Runs directory not found: {runs_dir}")
                return
                
            # Find matching run folder
            candidates = list(runs_dir.glob(f"*{run_id}*"))
            if not candidates:
                print(f"⚠️ Could not find run matching '{run_id}' in {runs_dir}")
                return
            if len(candidates) > 1:
                print(f"⚠️ Ambiguous run ID '{run_id}'. Found multiple: {[c.name for c in candidates]}. Using first: {candidates[0].name}")
                
            run_path = candidates[0]
            
            # Resolve Checkpoint File
            if ckpt_type == 'best':
                path = run_path / "models" / "best_model.ckpt"
            elif ckpt_type == 'last':
                path = run_path / "models" / "last_model.ckpt"
            else:
                path = run_path / "models" / f"{ckpt_type}.ckpt"
                
            path = str(path)
            print(f"Resolved pretrained path: {path}")

        print(f"Loading pre-trained weights from {path}...")
        try:
            checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        except Exception as e:
            print(f"FAILED to load checkpoint: {e}")
            return

        state_dict = checkpoint['model_state_dict']
        model_dict = self.model.state_dict()
        
        # --- Key Remapping Logic ---
        new_state_dict = {}
        
        # Check if we are loading from CLIP (video_encoder.*) into Seq2Seq (encoder.*)
        has_video_encoder = any('video_encoder.' in k for k in state_dict.keys())
        has_encoder = any('encoder.' in k for k in model_dict.keys())
        
        if has_video_encoder and has_encoder:
            print("Detected CLIP checkpoint -> Remapping 'video_encoder.*' to 'encoder.*'")
            for k, v in state_dict.items():
                if k.startswith('video_encoder.'):
                    new_key = k.replace('video_encoder.', 'encoder.')
                    new_state_dict[new_key] = v
                else:
                    new_state_dict[k] = v
            state_dict = new_state_dict
            
        # Filter out unnecessary keys (heads, mismatched shapes)
        pretrained_dict = {k: v for k, v in state_dict.items() if k in model_dict and v.shape == model_dict[k].shape}
        
        print(f"Matched {len(pretrained_dict)} layers (out of {len(model_dict)} in current model).")
        
        if len(pretrained_dict) == 0:
            print("⚠️ WARNING: No layers matched! Checkpoint might be incompatible.")
            
        model_dict.update(pretrained_dict)
        self.model.load_state_dict(model_dict)
        print("Weights loaded successfully.")

    def _decode_batch(self, log_probs: torch.Tensor) -> List[str]:
        log_probs = log_probs.permute(1, 0, 2)
        preds = torch.argmax(log_probs, dim=2)
        decoded = []
        for i in range(preds.shape[0]):
            pred_indices = preds[i].tolist()
            
            # CTC Decode: Collapse repeats and remove blank (0)
            collapsed_indices = []
            prev_idx = -1
            for idx in pred_indices:
                if idx != prev_idx and idx != 0:
                    # No shift needed
                    collapsed_indices.append(idx)
                prev_idx = idx
            
            # Decode using tokenizer
            if collapsed_indices:
                try:
                    text = self.tokenizer.decode(collapsed_indices)
                except Exception:
                    text = ""
            else:
                text = ""
            decoded.append(text)
        return decoded

    def _init_model(self, config: dict) -> nn.Module:
        model_config = config.get('model', {}).copy()
        model_type = model_config.pop('type', 'tcn')
        
        # Clean up keys not meant for model constructor
        model_config.pop('tokenizer_name', None)
        model_config.pop('downsampling_factor', None) # Often used by data loader/engine, not model
        model_config.pop('tokenizer_token_limit', None)
        model_config.pop('pretrained_checkpoint', None)
        model_config.pop('pretrained_run_id', None)
        model_config.pop('pretrained_ckpt_type', None)

        
        # Num classes = BPE Vocab (since we reuse [PAD] as Blank)
        if self.mode == 'pretrain':
             # For pretraining (MAE), we predict input features, not classes
             num_classes = model_config.get('input_dim', 602)
        else:
             # Standard CTC/Seq2Seq: Predict Text Tokens
             if self.tokenizer is not None:
                 if hasattr(self.tokenizer, 'get_vocab_size'):
                     num_classes = self.tokenizer.get_vocab_size()
                 elif hasattr(self.tokenizer, 'vocab_size'):
                     num_classes = self.tokenizer.vocab_size
                 else:
                     num_classes = self.vocab_size
             else:
                  num_classes = self.vocab_size
             
        print(f"Initializing Model: {model_type.upper()} with Num Classes: {num_classes} (Mode: {self.mode})")
        
        # Inject standard params that aren't in config but needed
        model_config['num_classes'] = num_classes
        
        # Handle input_dim default if missing (backward compatibility)
        if 'input_dim' not in model_config:
            model_config['input_dim'] = 602

        # Remove Adapter-Specific Args
        for k in ['input_type', 'kmeans_k', 'vocab_size', 'token_embed_dim', 'k_values']: 
            # Note: input_dim MIGHT be needed by model (e.g. TCN/Conformer input projection). 
            # If input_type is 'tokens', the model actually sees 'embedding_dim' sized inputs.
            # But usually 'input_dim' config key IS the embedding dim if we set it so.
            # However, if 'input_type' is tokens, the Adapter handles embedding, so the Model sees (B, T, D=64).
            # The Model needs to know input_dim=64.
            # config['model']['input_dim'] should be set to 64 in sweep.
            # So we KEEP input_dim.
            # We REMOVE input_type, kmeans_k, and vocab_size (used for embedding layer only).
            model_config.pop(k, None)

        # New: Architecture Mode (CTC vs Seq2Seq)
        self.architecture = model_config.pop('architecture', 'ctc')
        
        if model_type == 'seq2seq_llm':
            self.architecture = 'seq2seq_llm'
            print(f"Initializing Seq2Seq-LLM with Frozen Decoder")
            from .architectures.seq2seq_llm import Seq2SeqLLM
            return Seq2SeqLLM(**model_config)

        if self.architecture == 'seq2seq':
            print(f"Initializing Seq2Seq Model with Encoder: {model_type}")
            
            # Encoder Config
            # We want the encoder to output features (hidden_dim), not classes.
            encoder_kwargs = model_config.copy()
            encoder_kwargs['num_classes'] = encoder_kwargs.get('hidden_dim', 256)
            
            # Filter out Decoder/Seq2Seq specific args so Conformer doesn't crash (Strict Configs)
            # Also filter out component-specific args that might have leaked into config
            for k in ['decoder_layers', 'decoder_heads', 'target_vocab_size', 'pretrained_checkpoint', 'pretrained_run_id', 'pretrained_ckpt_type', 'components', 'token_embed_dim', 'k_values']:
                encoder_kwargs.pop(k, None)
            
            if model_type == 'conformer':
                from .architectures.conformer import ConformerModel
                encoder = ConformerModel(**encoder_kwargs)
            elif model_type == 'asl_translator':
                from .architectures.asl_translator import ASLTranslator
                # Crucial: Tell ASLTranslator to return features, not logits
                encoder_kwargs['output_format'] = 'features'
                # Ensure multi_encoder is passed (it should be in encoder_kwargs if in config)
                encoder = ASLTranslator(**encoder_kwargs)
            elif model_type == 'dual_conformer':
                from .architectures.dual_conformer import DualConformerModel
                encoder = DualConformerModel(**encoder_kwargs)
            else:
                raise ValueError(f"Seq2Seq currently only supports 'conformer', 'asl_translator', or 'dual_conformer' encoder. Got: {model_type}")
                
            from .seq2seq import Seq2SeqModel
            # Pass remaining config (hidden_dim, etc.) to Seq2SeqModel
            # num_classes is already in model_config
            # Fix 11: Pass dedicated CTC vocab size
            model_config['ctc_num_classes'] = self.ctc_vocab_size
            return Seq2SeqModel(encoder=encoder, **model_config)

        if self.architecture == 'clip':
             print(f"Initializing SignCLIP Model")
             from .clip import SignCLIPModel
             # Filter args
             clip_kwargs = model_config.copy()
             return SignCLIPModel(vocab_size=self.vocab_size, **clip_kwargs)

        # Standard CTC Initialization
        if model_type == 'gru':
            from .architectures.gru import GRUModel
            return GRUModel(**model_config)
        elif model_type == 'lstm':
            from .architectures.lstm import LSTMModel
            return LSTMModel(**model_config)
        elif model_type == 'transformer':
            from .architectures.transformer import TransformerModel
            return TransformerModel(**model_config)
        elif model_type == 'conformer':
            from .architectures.conformer import ConformerModel
            return ConformerModel(**model_config)
        elif model_type == 'tcn':
            from .architectures.tcn import TCNModel
            return TCNModel(**model_config)
        elif model_type == 'gcn':
            from .gcn import STGCN
            return STGCN(**model_config)
        else:
            # Default to ASLTranslator (Squeezeformer/TCN hybrid)
            from .architectures.asl_translator import ASLTranslator
            # ASLTranslator expects specific args + mode. 
            # We inject mode from adapter
            model_config['mode'] = self.mode
            return ASLTranslator(**model_config)

    def _encode_batch(self, texts: List[str]) -> Tuple[torch.Tensor, torch.Tensor]:
        encoded = []
        lengths = []
        for t in texts:
            enc = []
            for c in t:
                idx = self.char_to_idx.get(c.lower())
                if idx is not None:
                    enc.append(idx)
            encoded.extend(enc)
            lengths.append(len(enc))
        return torch.tensor(encoded, dtype=torch.long), torch.tensor(lengths, dtype=torch.long)
