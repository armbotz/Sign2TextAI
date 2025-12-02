import torch
import torch.nn as nn
from typing import Any, Dict, Tuple, List
from pathlib import Path
from torchmetrics.text import WordErrorRate, BLEUScore, CharErrorRate

from .base import BaseModelAdapter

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
        
        # Vocab Definition
        self.VOCAB = " abcdefghijklmnopqrstuvwxyz0123456789.,!?'"
        self.char_to_idx = {c: i+1 for i, c in enumerate(self.VOCAB)} # 0 is blank
        self.idx_to_char = {i+1: c for i, c in enumerate(self.VOCAB)}
        
        # Initialize Model
        self.model = self._init_model(config)
        self.model.to(device)
        
        # Load Pre-trained Weights if specified
        pretrained_path = config.get('model', {}).get('pretrained_checkpoint', None)
        if pretrained_path:
            self.load_pretrained(pretrained_path)
        
        # Optimizer & Scheduler
        lr = config.get('training', {}).get('lr', 0.001)
        epochs = config.get('trainer', {}).get('epochs', 20)
        
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-4)
        
        self.scheduler = None
        if steps_per_epoch:
            total_steps = epochs * steps_per_epoch
            self.scheduler = torch.optim.lr_scheduler.OneCycleLR(
                self.optimizer,
                max_lr=lr,
                total_steps=total_steps,
                pct_start=0.1,
                anneal_strategy='cos'
            )
        
        # Loss & Metrics
        if self.mode == 'pretrain':
            self.criterion = nn.MSELoss()
        else:
            self.criterion_ctc = nn.CTCLoss(blank=0, zero_infinity=True)
            # Label Smoothing (CrossEntropy) - Optional, for now just CTC
            # To add CE, we need an autoregressive head or similar. 
            # For this plan, we stick to CTC as primary.
            
            self.wer = WordErrorRate().to(device)
            self.cer = CharErrorRate().to(device)
            self.bleu = BLEUScore().to(device)
        
        # AMP Scaler
        self.use_amp = config.get('training', {}).get('amp', False) and device == 'cuda'
        self.scaler = torch.amp.GradScaler('cuda', enabled=self.use_amp)
        
    def train_step(self, batch: Any) -> Dict[str, float]:
        self.model.train()
        
        kps = batch['keypoints'].to(self.device)
        lengths = batch['lengths'].to(self.device)
        
        if self.mode == 'pretrain':
            targets = batch['target_keypoints'].to(self.device)
        else:
            texts = batch['texts']
            targets, target_lengths = self._encode_batch(texts)
            targets = targets.to(self.device)
            target_lengths = target_lengths.to(self.device)
        
        self.optimizer.zero_grad()
        
        with torch.amp.autocast('cuda', enabled=self.use_amp):
            outputs = self.model(kps, lengths)
            
            if self.mode == 'pretrain':
                # outputs: (B, T, 602), targets: (B, T, 602)
                # Masked positions are 0 in input, but we want to predict them.
                # Loss should be calculated on ALL frames or just masked ones?
                # Standard MAE calculates on masked ones. 
                # But here we just do MSE on everything for simplicity first.
                loss = self.criterion(outputs, targets)
            else:
                # outputs: (B, T, C) -> (T, B, C) for CTC
                outputs = outputs.permute(1, 0, 2)
                log_probs = nn.functional.log_softmax(outputs, dim=2)
                loss = self.criterion_ctc(log_probs, targets, lengths, target_lengths)
        
        self.scaler.scale(loss).backward()
        self.scaler.unscale_(self.optimizer)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        
        if self.scheduler:
            try:
                self.scheduler.step()
            except ValueError:
                pass
        
        return {'loss': loss.item()}
        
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
                targets, target_lengths = self._encode_batch(texts)
                targets = targets.to(self.device)
                target_lengths = target_lengths.to(self.device)
                
                outputs_perm = outputs.permute(1, 0, 2)
                log_probs = nn.functional.log_softmax(outputs_perm, dim=2)
                loss = self.criterion_ctc(log_probs, targets, lengths, target_lengths)
                
                decoded_preds = self._decode_batch(log_probs)
                
                metrics['val_loss'] = loss.item()
                metrics['val_wer'] = self.wer(decoded_preds, texts).item()
                metrics['val_cer'] = self.cer(decoded_preds, texts).item()
                metrics['val_bleu'] = self.bleu(decoded_preds, [[t] for t in texts]).item()
            
        return metrics

    def save(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'config': self.config
        }, path)

    def load(self, path: str):
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
    def load_pretrained(self, path: str):
        """
        Loads encoder weights from a pre-trained checkpoint.
        Ignores heads (decoder/classifier) mismatch.
        """
        print(f"Loading pre-trained weights from {path}...")
        checkpoint = torch.load(path, map_location=self.device)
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
            chars = []
            prev_idx = -1
            for idx in pred_indices:
                if idx != prev_idx and idx != 0:
                    char = self.idx_to_char.get(idx, "")
                    chars.append(char)
                prev_idx = idx
            decoded.append("".join(chars))
        return decoded

    def _init_model(self, config: dict) -> nn.Module:
        # Always use ASLTranslator for now
        from .architectures.asl_translator import ASLTranslator
        
        num_classes = len(self.VOCAB) + 1
        input_dim = config.get('model', {}).get('input_dim', 602)
        hidden_dim = config.get('model', {}).get('hidden_dim', 256)
        num_layers = config.get('model', {}).get('num_layers', 4)
        dropout = config.get('model', {}).get('dropout', 0.1)
        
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
