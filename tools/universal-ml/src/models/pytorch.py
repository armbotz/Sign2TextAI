import torch
import torch.nn as nn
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
        from tokenizers import Tokenizer
        tokenizer_path = Path(__file__).parent.parent / "data" / "tokenizer.json"
        if not tokenizer_path.exists():
             raise FileNotFoundError(f"Tokenizer not found at {tokenizer_path}")
        
        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self.vocab_size = self.tokenizer.get_vocab_size()
        
        # CTC Blank Token
        # Use [PAD] as blank token
        self.blank_idx = self.tokenizer.token_to_id("[PAD]")
        if self.blank_idx is None:
             self.blank_idx = 0
             
        # We use the existing vocab size, no need to add +1 if we reuse PAD
        # But we must ensure the model output size matches vocab_size
        # The model init likely uses config['model']['num_classes'] or similar.
        # Let's check how _init_model uses it.
        
        # Initialize Model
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
            self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode='min',
                factor=0.5,
                patience=3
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
        
        # AMP Scaler
        self.use_amp = config.get('training', {}).get('amp', False) and device == 'cuda'
        self.scaler = torch.amp.GradScaler('cuda', enabled=self.use_amp)
        
        # Anti-Blank Regularization
        self.anti_blank_weight = config.get('training', {}).get('anti_blank_weight', 0.0)
        if self.anti_blank_weight > 0:
            print(f"⚠️ Anti-Blank Regularization Enabled: Weight = {self.anti_blank_weight}")
        
    def train_step(self, batch: Any, batch_idx: int = 0, accum_steps: int = 1) -> Dict[str, float]:
        self.model.train()
        
        # Zero grad at the start of accumulation cycle
        if batch_idx % accum_steps == 0:
            self.optimizer.zero_grad()
        
        kps = batch['keypoints'].to(self.device)
        lengths = batch['lengths'].to(self.device)
        
        if self.mode == 'pretrain':
            targets = batch['target_keypoints'].to(self.device)
            mask = batch['mask'].to(self.device)
        else:
            # Use pre-tokenized IDs from DataProvider
            targets = batch['token_ids'].to(self.device)
            target_lengths = batch['token_lengths'].to(self.device)
            
            # No shifting needed as we use [PAD] (index 0) as blank
            # targets = targets + 1
        
        with torch.amp.autocast('cuda', enabled=self.use_amp):
            outputs = self.model(kps, lengths)
            
            if self.mode == 'pretrain':
                # MSE Loss ONLY on masked frames
                # outputs: (B, T, C), targets: (B, T, C), mask: (B, T)
                error = (outputs - targets) ** 2
                mask_expanded = mask.unsqueeze(-1) # (B, T, 1)
                
                # Sum of errors in masked region
                masked_error = error * mask_expanded
                sum_error = masked_error.sum()
                
                # Count of masked elements (Time * Channels)
                # Avoid division by zero
                count = mask_expanded.sum() * outputs.shape[-1]
                loss = sum_error / (count + 1e-6)
                
            else:
                outputs = outputs.permute(1, 0, 2)
                log_probs = nn.functional.log_softmax(outputs, dim=2)
                loss = self.criterion_ctc(log_probs, targets, lengths, target_lengths)
                
                # Anti-Blank Penalty
                if self.anti_blank_weight > 0:
                    # log_probs: (T, N, C)
                    # We want to penalize high probability of Blank (Index 0)
                    probs = log_probs.exp()
                    blank_probs = probs[:, :, self.blank_idx]
                    penalty = blank_probs.mean()
                    
                    loss = loss + (self.anti_blank_weight * penalty)
                    
                    # Store for logging (hacky way to pass it out)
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
            
            if self.scheduler and self.scheduler_type != 'plateau':
                try:
                    self.scheduler.step()
                except ValueError:
                    pass
        
        if hasattr(self, 'last_blank_prob'):
            metrics['blank_prob'] = self.last_blank_prob
            
            
        return metrics
        
    def on_epoch_end(self, metrics: Dict[str, float]):
        """
        Called at the end of each epoch.
        Used for ReduceLROnPlateau.
        """
        if self.scheduler and self.scheduler_type == 'plateau':
            val_loss = metrics.get('val_loss')
            if val_loss is not None:
                self.scheduler.step(val_loss)

    def val_step(self, batch: Any) -> Dict[str, float]:
        self.model.eval()
        
        kps = batch['keypoints'].to(self.device)
        lengths = batch['lengths'].to(self.device)
        
        metrics = {}
        
        with torch.no_grad():
            outputs = self.model(kps, lengths)
            
            if self.mode == 'pretrain':
                targets = batch['target_keypoints'].to(self.device)
                loss = self.criterion(outputs, targets)
                metrics['val_loss'] = loss.item()
            else:
                texts = batch['texts']
                # Use pre-tokenized IDs
                targets = batch['token_ids'].to(self.device)
                target_lengths = batch['token_lengths'].to(self.device)
                
                # No shifting needed
                # targets = targets + 1
                
                outputs_perm = outputs.permute(1, 0, 2)
                log_probs = nn.functional.log_softmax(outputs_perm, dim=2)
                loss = self.criterion_ctc(log_probs, targets, lengths, target_lengths)
                
                decoded_preds = self._decode_batch(log_probs)
                
                metrics['val_loss'] = loss.item()
                metrics['val_wer'] = self.wer(decoded_preds, texts).item()
                metrics['val_cer'] = self.cer(decoded_preds, texts).item()
                metrics['val_bleu'] = self.bleu(decoded_preds, [[t] for t in texts]).item()
                
                # Return predictions for logging (only needed for first batch usually, but we return always)
                metrics['preds'] = decoded_preds
                metrics['targets'] = texts
            
        return metrics

    def save(self, path: str, epoch: int, global_step: int, best_val_loss: float = None):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        checkpoint = {
            'epoch': epoch,
            'global_step': global_step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'config': self.config,
            'best_val_loss': best_val_loss
        }
        if self.scheduler:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()
            
        torch.save(checkpoint, path)

    def load(self, path: str) -> Dict[str, Any]:
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        missing, unexpected = self.model.load_state_dict(checkpoint['model_state_dict'], strict=False)
        if missing:
            print(f"⚠️ Warning: Missing keys in checkpoint: {len(missing)} keys (e.g., {missing[:3]})")
        if unexpected:
            print(f"⚠️ Warning: Unexpected keys in checkpoint: {len(unexpected)} keys (e.g., {unexpected[:3]})")
            
        if 'optimizer_state_dict' in checkpoint:
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if self.scheduler and 'scheduler_state_dict' in checkpoint:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            
        return {
            'epoch': checkpoint.get('epoch', 0),
            'global_step': checkpoint.get('global_step', 0),
            'best_val_loss': checkpoint.get('best_val_loss', float('inf'))
        }
        
    def load_pretrained(self, path: str):
        """
        Loads encoder weights from a pre-trained checkpoint.
        Ignores heads (decoder/classifier) mismatch.
        """
        print(f"Loading pre-trained weights from {path}...")
        # weights_only=False needed for OmegaConf objects in checkpoint
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        state_dict = checkpoint['model_state_dict']
        
        model_dict = self.model.state_dict()
        
        # Filter out unnecessary keys (heads)
        # We assume encoder layers have same names
        pretrained_dict = {k: v for k, v in state_dict.items() if k in model_dict and v.shape == model_dict[k].shape}
        
        # Specific check: If loading pretrain (decoder) into finetune (classifier), skip head
        # If keys don't match exactly (e.g. decoder vs classifier), they are filtered above.
        
        model_dict.update(pretrained_dict)
        self.model.load_state_dict(model_dict)
        print(f"Loaded {len(pretrained_dict)}/{len(model_dict)} layers.")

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
        model_type = config.get('model', {}).get('type', 'tcn')
        
        # Num classes = BPE Vocab (since we reuse [PAD] as Blank)
        num_classes = self.vocab_size
        print(f"Initializing Model: {model_type.upper()} with Num Classes: {num_classes} (Vocab {self.vocab_size})")
        
        input_dim = config.get('model', {}).get('input_dim', 602)
        hidden_dim = config.get('model', {}).get('hidden_dim', 256)
        num_layers = config.get('model', {}).get('num_layers', 4)
        dropout = config.get('model', {}).get('dropout', 0.1)
        
        if model_type == 'gru':
            from .architectures.gru import GRUModel
            return GRUModel(
                num_classes=num_classes,
                input_dim=input_dim,
                hidden_dim=hidden_dim,
                num_layers=num_layers,
                dropout=dropout
            )
        elif model_type == 'lstm':
            from .architectures.lstm import LSTMModel
            return LSTMModel(
                num_classes=num_classes,
                input_dim=input_dim,
                hidden_dim=hidden_dim,
                num_layers=num_layers,
                dropout=dropout
            )
        elif model_type == 'transformer':
            from .architectures.transformer import TransformerModel
            nhead = config.get('model', {}).get('nhead', 4)
            return TransformerModel(
                num_classes=num_classes,
                input_dim=input_dim,
                hidden_dim=hidden_dim,
                num_layers=num_layers,
                nhead=nhead,
                dropout=dropout
            )
        elif model_type == 'conformer':
            from .architectures.conformer import ConformerModel
            nhead = config.get('model', {}).get('nhead', 4)
            return ConformerModel(
                num_classes=num_classes,
                input_dim=input_dim,
                hidden_dim=hidden_dim,
                num_layers=num_layers,
                nhead=nhead,
                dropout=dropout
            )
        else:
            # Default to ASLTranslator (Squeezeformer/TCN hybrid)
            # Used for 'tcn' or explicit 'asl_translator'
            from .architectures.asl_translator import ASLTranslator
            return ASLTranslator(
                num_classes=num_classes,
                input_dim=input_dim,
                hidden_dim=hidden_dim,
                num_layers=num_layers,
                dropout=dropout,
                mode=self.mode
            )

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
