import torch
import torch.nn as nn
import torch.optim as optim
from typing import Dict, Any
from pathlib import Path
from .base import BaseModelAdapter

class PyTorchAdapter(BaseModelAdapter):
    """
    Generic Adapter for PyTorch models.
    Handles device placement, training steps, and checkpointing.
    """
    def __init__(self, config: dict, model: nn.Module, device: str = "cuda"):
        super().__init__(config, device)
        self.model = model.to(self.device)
        
        # Optimizer Setup
        lr = config.get('training', {}).get('lr', 1e-4)
        self.optimizer = optim.AdamW(self.model.parameters(), lr=lr)
        
        # Loss Function (CTC for ASL)
        self.criterion = nn.CTCLoss(blank=0, zero_infinity=True)
        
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
        self.scaler.step(self.optimizer)
        self.scaler.update()
        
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
            logits = self.model(kps, lengths)
            logits = logits.permute(1, 0, 2)
            log_probs = nn.functional.log_softmax(logits, dim=2)
            
            loss = self.criterion(log_probs, targets, lengths, target_lengths)
            
        return {'loss': loss.item()}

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

    def _encode_batch(self, texts):
        # Simple local encoder for Phase 3
        # TODO: Centralize this
        VOCAB = " abcdefghijklmnopqrstuvwxyz0123456789.,!?'"
        CHAR_TO_IDX = {c: i + 1 for i, c in enumerate(VOCAB)}
        
        encoded = []
        for t in texts:
            encoded.append(torch.tensor([CHAR_TO_IDX.get(c.lower(), 0) for c in t], dtype=torch.long))
            
        targets = torch.cat(encoded)
        lengths = torch.tensor([len(t) for t in encoded], dtype=torch.long)
        
        return targets, lengths
