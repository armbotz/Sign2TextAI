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

        
        # CTC Blank Token
        # Use [PAD] as blank token
        self.blank_idx = self.tokenizer.token_to_id("[PAD]")
        if self.blank_idx is None:
             self.blank_idx = 0
             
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
             embedding_dim = config.get('model', {}).get('input_dim', 64) # Should match model's expected dimension
             
             # Embedding Vocab: [0..K-1] + [PAD=K]
             # If using K=2048, tokens are 0..2047. Pad is 2048.
             self.token_pad_idx = kmeans_k 
             vocab_size = kmeans_k + 1
             
             self.src_embedding = nn.Embedding(num_embeddings=vocab_size, embedding_dim=embedding_dim, padding_idx=self.token_pad_idx)
             self.src_embedding.to(device) # Move to device!
             print(f"🧩 Input Type: TOKENS. Initialized Embedding Layer (Vocab={vocab_size}, Dim={embedding_dim}, Pad={self.token_pad_idx})")
             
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
            self.criterion_ctc = nn.CTCLoss(blank=self.blank_idx, zero_infinity=zero_inf)
            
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
        if video_tokens is not None:
             video_tokens = video_tokens.to(self.device)
             
        # Check if we should use tokens
        if self.input_type == 'tokens':
             if video_tokens is None or video_tokens.numel() <= 1:
                  # Fallback or Error if expected but not found?
                  # For mixed training, might continue? But for now assume consistent.
                  pass
             else:
                  # Embed Tokens -> (B, T, D)
                  # Replace 'kps' with embedded tokens
                  kps = self.src_embedding(video_tokens)
                  # 'lengths' should already be correct for tokens from dataset
                  
                  # Disable CTC for this batch/mode if tokenized
                  # (Already handled by config generally, but explicit override is safe)
                  pass
        
        if self.mode == 'pretrain':
            targets = batch['target_keypoints'].to(self.device)
            mask = batch['mask'].to(self.device)
        elif self.architecture == 'seq2seq':
            # Seq2Seq Training (Teacher Forcing)
            token_ids = batch['token_ids'].to(self.device)
            token_lengths = batch['token_lengths'].to(self.device)
            
            # Create BOS/EOS
            B = token_ids.size(0)
            BOS_ID = self.tokenizer.token_to_id("[CLS]") or 1 
            EOS_ID = self.tokenizer.token_to_id("[SEP]") or 2 
            PAD_ID = self.blank_idx # Usually 0
            UNK_ID = self.tokenizer.token_to_id("[UNK]") or 3
            
            bos = torch.full((B, 1), BOS_ID, device=self.device)
            eos = torch.full((B, 1), EOS_ID, device=self.device)
            
            # Input: BOS + Tokens
            tgt_in = torch.cat([bos, token_ids], dim=1) 
            
            # --- Input Token Masking (Posterior Collapse Fix) ---
            # Randomly replace input tokens with UNK to force decoder to look at encoder
            masking_prob = self.config.get('training', {}).get('token_masking_prob', 0.0)
            if masking_prob > 0:
                # Create mask: 1 = keep, 0 = mask
                # Don't mask BOS (col 0) or PAD
                mask_noise = torch.rand_like(tgt_in, dtype=torch.float) < masking_prob
                
                # Exclude BOS
                mask_noise[:, 0] = False
                # Exclude PAD
                is_pad = (tgt_in == PAD_ID)
                mask_noise = mask_noise & (~is_pad)
                
                # Apply Mask (Replace with UNK)
                if masking_prob > 0.0:
                     tgt_in = tgt_in.clone()
                     tgt_in[mask_noise] = UNK_ID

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
            
            # Output: Tokens + EOS
            tgt_out = torch.cat([token_ids, eos], dim=1)
            
            # Masks
            tgt_pad_mask = (tgt_in == self.blank_idx)
            L = tgt_in.size(1)
            tgt_mask = nn.Transformer.generate_square_subsequent_mask(L, device=self.device)
            
        else:
            # Standard CTC
            targets = batch['token_ids'].to(self.device)
            target_lengths = batch['token_lengths'].to(self.device)
        

        with torch.amp.autocast('cuda', enabled=self.use_amp):
            if self.architecture == 'seq2seq':
                 # Forward (Returns both logits and encoder_memory)
                 logits, encoder_memory = self.model(kps, lengths, tgt_in, tgt_mask=tgt_mask, tgt_pad_mask=tgt_pad_mask, teacher_forcing_ratio=teacher_forcing_ratio)
                 
                 # 1. Cross Entropy Loss (Decoder)
                 logits_flat = logits.view(-1, self.vocab_size)
                 tgt_out_flat = tgt_out.view(-1)
                 loss_ce = F.cross_entropy(logits_flat, tgt_out_flat, ignore_index=self.blank_idx, label_smoothing=self.label_smoothing)
                 
                 # 2. Hybrid CTC Loss (Encoder)
                 loss_ctc = torch.tensor(0.0, device=self.device)
                 
                 # Use dynamic weight from scheduler (set at start of train_step)
                 ctc_weight = getattr(self, 'ctc_weight', self.config.get('training', {}).get('ctc_weight', 0.0))
                 
                 if ctc_weight > 0 and hasattr(self.model, 'ctc_head'):
                     # Project Encoder Memory -> Vocab
                     # encoder_memory: (B, T_vid, Hidden)
                     ctc_logits = self.model.ctc_head(encoder_memory) # (B, T_vid, Vocab)
                     
                     # CTCLoss expects (T, B, Vocab) -> LogSoftmax
                     ctc_logits = ctc_logits.permute(1, 0, 2)
                     ctc_log_probs = F.log_softmax(ctc_logits, dim=2)
                     
                     # Targets for CTC = token_ids (No BOS/EOS usually needed? Or just raw tokens. Standard CTC uses raw tokens.)
                     # We reuse 'token_ids' from batch which is raw tokens without BOS/EOS
                     ctc_targets = batch['token_ids'].to(self.device).long()
                     ctc_target_lengths = batch['token_lengths'].to(self.device).long()
                     
                     loss_ctc = self.criterion_ctc(ctc_log_probs, ctc_targets, lengths, ctc_target_lengths)
                 
                 # Total Loss
                 loss = loss_ce + (ctc_weight * loss_ctc)
                 
                 # Logging
                 self.last_ce = loss_ce.item()
                 if ctc_weight > 0:
                     self.last_ctc = loss_ctc.item()
                 else:
                     if hasattr(self, 'last_ctc'): del self.last_ctc # Cleanup if weight drops to 0

                 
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
            
        
        # Scale loss for accumulation
        loss = loss / accum_steps
        
        self.scaler.scale(loss).backward()
        
        metrics = {'loss': loss.item() * accum_steps}
        
        # Step Optimizer only at end of accumulation cycle
        if (batch_idx + 1) % accum_steps == 0:
            self.scaler.unscale_(self.optimizer)
            
            # Log Grad Norm
            grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            metrics['grad_norm'] = grad_norm.item()
            
            self.scaler.step(self.optimizer)
            self.scaler.update()
            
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

    def val_step(self, batch: Any, compute_metrics: bool = True) -> Dict[str, float]:
        self.model.eval()
        
        kps = batch['keypoints'].to(self.device)
        lengths = batch['lengths'].to(self.device)
        
        # --- Handle Tokenized Input ---
        video_tokens = batch.get('video_tokens')
        if video_tokens is not None:
             video_tokens = video_tokens.to(self.device)
             
        # Check if we should use tokens
        if self.input_type == 'tokens':
             if video_tokens is not None and video_tokens.numel() > 1:
                  # Embed Tokens -> (B, T, D)
                  kps = self.src_embedding(video_tokens)
        
        metrics = {}
        
        with torch.no_grad():
            if self.architecture == 'seq2seq':
                 # 1. Validation Loss (Teacher Forcing) - Matching Training Objective
                 token_ids = batch['token_ids'].to(self.device)
                 token_lengths = batch['token_lengths'].to(self.device)
                 
                 B = token_ids.size(0)
                 BOS_ID = self.tokenizer.token_to_id("[CLS]") or 1 
                 EOS_ID = self.tokenizer.token_to_id("[SEP]") or 2 
                 
                 bos = torch.full((B, 1), BOS_ID, device=self.device)
                 eos = torch.full((B, 1), EOS_ID, device=self.device)
                 
                 tgt_in = torch.cat([bos, token_ids], dim=1)
                 tgt_out = torch.cat([token_ids, eos], dim=1)
                 
                 tgt_pad_mask = (tgt_in == self.blank_idx)
                 L = tgt_in.size(1)
                 tgt_mask = nn.Transformer.generate_square_subsequent_mask(L, device=self.device)
                 
                 logits, encoder_memory = self.model(kps, lengths, tgt_in, tgt_mask=tgt_mask, tgt_pad_mask=tgt_pad_mask)
                 
                 logits_flat = logits.view(-1, self.vocab_size)
                 tgt_out_flat = tgt_out.view(-1)
                 
                 val_loss_ce = F.cross_entropy(logits_flat, tgt_out_flat, ignore_index=self.blank_idx, label_smoothing=self.label_smoothing)
                 metrics['Loss/Val_CE'] = val_loss_ce.item()
                 
                 # CTC Validation Loss
                 ctc_weight = getattr(self, 'ctc_weight', self.config.get('training', {}).get('ctc_weight', 0.0))
                 if ctc_weight > 0 and hasattr(self.model, 'ctc_head'):
                     ctc_logits = self.model.ctc_head(encoder_memory)
                     ctc_logits = ctc_logits.permute(1, 0, 2)
                     ctc_log_probs = F.log_softmax(ctc_logits, dim=2)
                     
                     ctc_targets = batch['token_ids'].to(self.device).long()
                     ctc_target_lengths = batch['token_lengths'].to(self.device).long()
                     
                     val_loss_ctc = self.criterion_ctc(ctc_log_probs, ctc_targets, lengths, ctc_target_lengths)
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
                loss = self.criterion(outputs, targets)
                metrics['val_loss'] = loss.item()

            
            else:
                texts = batch['texts']
                targets = batch['token_ids'].to(self.device)
                target_lengths = batch['token_lengths'].to(self.device)
                
                outputs = self.model(kps, lengths)
                outputs_perm = outputs.permute(1, 0, 2)
                log_probs = nn.functional.log_softmax(outputs_perm, dim=2)
                loss = self.criterion_ctc(log_probs, targets, lengths, target_lengths)
                
                decoded_preds = self._decode_batch(log_probs)
                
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
             num_classes = self.vocab_size
             
        print(f"Initializing Model: {model_type.upper()} with Num Classes: {num_classes} (Mode: {self.mode})")
        
        # Inject standard params that aren't in config but needed
        model_config['num_classes'] = num_classes
        
        # Handle input_dim default if missing (backward compatibility)
        if 'input_dim' not in model_config:
            model_config['input_dim'] = 602

        # Remove Adapter-Specific Args
        for k in ['input_type', 'kmeans_k']: 
            # Note: input_dim MIGHT be needed by model (e.g. TCN/Conformer input projection). 
            # If input_type is 'tokens', the model actually sees 'embedding_dim' sized inputs.
            # But usually 'input_dim' config key IS the embedding dim if we set it so.
            # However, if 'input_type' is tokens, the Adapter handles embedding, so the Model sees (B, T, D=64).
            # The Model needs to know input_dim=64.
            # config['model']['input_dim'] should be set to 64 in sweep.
            # So we KEEP input_dim.
            # We REMOVE input_type and kmeans_k.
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
            for k in ['decoder_layers', 'decoder_heads', 'target_vocab_size', 'pretrained_checkpoint', 'pretrained_run_id', 'pretrained_ckpt_type']:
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
            # num_classes is already in model_config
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
