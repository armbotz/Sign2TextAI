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
        
        # Vocab Definition
        self.VOCAB = " abcdefghijklmnopqrstuvwxyz0123456789.,!?'"
        self.char_to_idx = {c: i+1 for i, c in enumerate(self.VOCAB)} # 0 is blank
        self.idx_to_char = {i+1: c for i, c in enumerate(self.VOCAB)}
        
        # Initialize Model
        self.model = self._init_model(config)
        self.model.to(device)
        
        # Optimizer & Scheduler
        lr = config.get('training', {}).get('lr', 0.001)
        epochs = config.get('trainer', {}).get('epochs', 20)
        
        # Use AdamW for better regularization
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-4)
        
        self.scheduler = None
        if steps_per_epoch:
            total_steps = epochs * steps_per_epoch
            print(f"Initializing OneCycleLR with total_steps={total_steps} (epochs={epochs}, steps={steps_per_epoch})")
            self.scheduler = torch.optim.lr_scheduler.OneCycleLR(
                self.optimizer,
                max_lr=lr,
                total_steps=total_steps,
                pct_start=0.1, # 10% warmup
                anneal_strategy='cos'
            )
        
        # Loss
        self.criterion = nn.CTCLoss(blank=0, zero_infinity=True)
        
        # Metrics
        self.wer = WordErrorRate().to(device)
        self.cer = CharErrorRate().to(device)
        self.bleu = BLEUScore().to(device)
        
        # AMP Scaler
        self.use_amp = config.get('training', {}).get('amp', False) and device == 'cuda'
        # Use new torch.amp API
        self.scaler = torch.amp.GradScaler('cuda', enabled=self.use_amp)
        if self.use_amp:
            print("AMP Enabled: Using Automatic Mixed Precision")
        
    def train_step(self, batch: Any) -> Dict[str, float]:
        self.model.train()
        
        kps = batch['keypoints'].to(self.device)
        lengths = batch['lengths'].to(self.device)
        texts = batch['texts']
        
        targets, target_lengths = self._encode_batch(texts)
        targets = targets.to(self.device)
        target_lengths = target_lengths.to(self.device)
        
        self.optimizer.zero_grad()
        
        # Forward with AMP
        with torch.amp.autocast('cuda', enabled=self.use_amp):
            logits = self.model(kps, lengths)
            logits = logits.permute(1, 0, 2)
            log_probs = nn.functional.log_softmax(logits, dim=2)
            loss = self.criterion(log_probs, targets, lengths, target_lengths)
        
        # Backward with Scaler
        self.scaler.scale(loss).backward()
        
        # Gradient Clipping
        self.scaler.unscale_(self.optimizer)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        
        self.scaler.step(self.optimizer)
        self.scaler.update()
        
        if self.scheduler:
            try:
                self.scheduler.step()
            except ValueError:
                # OneCycleLR throws ValueError if stepped beyond total_steps.
                # This can happen if DataLoader length is slightly off (e.g. due to filtering or sharding).
                # We ignore it to allow training to finish.
                pass
        
        return {'loss': loss.item()}
        
    def val_step(self, batch: Any) -> Dict[str, float]:
        self.model.eval()
        
        kps = batch['keypoints'].to(self.device)
        lengths = batch['lengths'].to(self.device)
        texts = batch['texts']
        
        targets, target_lengths = self._encode_batch(texts)
        targets = targets.to(self.device)
        target_lengths = target_lengths.to(self.device)
        
        with torch.no_grad():
            # Forward
            logits = self.model(kps, lengths)
            logits = logits.permute(1, 0, 2)
            log_probs = nn.functional.log_softmax(logits, dim=2)
            loss = self.criterion(log_probs, targets, lengths, target_lengths)
            
            # Decode for Metrics
            decoded_preds = self._decode_batch(log_probs)
            
            # Calculate Metrics
            # WER expects (preds, target)
            val_wer = self.wer(decoded_preds, texts)
            val_cer = self.cer(decoded_preds, texts)
            
            # BLEU expects (preds, target) where target is list of lists
            bleu_targets = [[t] for t in texts]
            val_bleu = self.bleu(decoded_preds, bleu_targets)
            
        return {
            'val_loss': loss.item(),
            'val_wer': val_wer.item(),
            'val_cer': val_cer.item(),
            'val_bleu': val_bleu.item()
        }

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

    def _decode_batch(self, log_probs: torch.Tensor) -> List[str]:
        """
        Greedy decode of CTC output.
        log_probs: (T, N, C)
        """
        # (T, N, C) -> (N, T, C)
        log_probs = log_probs.permute(1, 0, 2)
        preds = torch.argmax(log_probs, dim=2) # (N, T)
        
        decoded = []
        for i in range(preds.shape[0]):
            pred_indices = preds[i].tolist()
            
            # CTC Decode: collapse repeats, remove blank (0)
            chars = []
            prev_idx = -1
            for idx in pred_indices:
                if idx != prev_idx and idx != 0:
                    # Map index back to char
                    char = self.idx_to_char.get(idx, "")
                    chars.append(char)
                prev_idx = idx
            decoded.append("".join(chars))
            
        return decoded

    def _init_model(self, config: dict) -> nn.Module:
        type = config.get('model', {}).get('type', 'tcn')
        
        # Common parameters
        num_classes = len(self.VOCAB) + 1 # +1 for blank
        
        input_dim = config.get('model', {}).get('input_dim', 1629)
        hidden_dim = config.get('model', {}).get('hidden_dim', 256)
        num_layers = config.get('model', {}).get('num_layers', 3)
        dropout = config.get('model', {}).get('dropout', 0.1)
        
        # Import architectures dynamically or statically
        if type == 'tcn':
            from .architectures.tcn import TCNModel
            return TCNModel(
                num_classes=num_classes,
                input_dim=input_dim,
                hidden_dim=hidden_dim,
                num_layers=num_layers,
                dropout=dropout
            )
        elif type == 'lstm':
            from .architectures.lstm import LSTMModel
            return LSTMModel(
                num_classes=num_classes,
                input_dim=input_dim,
                hidden_dim=hidden_dim,
                num_layers=num_layers,
                dropout=dropout
            )
        elif type == 'gru':
            from .architectures.gru import GRUModel
            return GRUModel(
                num_classes=num_classes,
                input_dim=input_dim,
                hidden_dim=hidden_dim,
                num_layers=num_layers,
                dropout=dropout
            )
        elif type == 'transformer':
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
        elif type == 'conformer':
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
            raise ValueError(f"Unknown model type: {type}")

    def _encode_batch(self, texts: List[str]) -> Tuple[torch.Tensor, torch.Tensor]:
        # Correct encoding using self.char_to_idx
        encoded = []
        lengths = []
        for t in texts:
            enc = []
            for c in t:
                # Lowercase and map, default to blank (0) or skip?
                # Better to skip unknown chars or map to a special UNK token if we had one.
                # For now, skip unknown.
                idx = self.char_to_idx.get(c.lower())
                if idx is not None:
                    enc.append(idx)
            
            encoded.extend(enc)
            lengths.append(len(enc))
            
        return torch.tensor(encoded, dtype=torch.long), torch.tensor(lengths, dtype=torch.long)
