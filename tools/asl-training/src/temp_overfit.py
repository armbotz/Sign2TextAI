import argparse
import torch
import torch.nn as nn
import torch.optim as optim
import logging
import sys
import time
import numpy as np
from pathlib import Path

from .config import load_config
from .dataset import get_dataloaders
from .models import create_model
from .train import encode_text, decode_text, VOCAB, BLANK_IDX

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)

def overfit_batch(config_path: str):
    # 1. Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    
    cfg = load_config(config_path)
    
    # 2. Get ONE batch
    logger.info("Loading one batch...")
    train_loader, _ = get_dataloaders(cfg.__dict__)
    batch = next(iter(train_loader))
    
    kps = batch['keypoints'].to(device)
    lengths = batch['lengths'].to(device)
    texts = batch['texts']
    
    logger.info(f"Batch size: {len(texts)}")
    logger.info(f"First target: '{texts[0]}'")
    
    # 3. Model
    num_classes = len(VOCAB) + 1
    model = create_model(cfg.__dict__, num_classes).to(device)
    model_type = cfg.model.get('type', 'baseline')
    logger.info(f"Created {model_type.upper()} model")
    
    optimizer = optim.AdamW(model.parameters(), lr=0.001) # Aggressive LR
    criterion = nn.CTCLoss(blank=BLANK_IDX, zero_infinity=True)
    
    # 4. Overfit Loop
    model.train()
    
    targets = [encode_text(t) for t in texts]
    target_lengths = torch.tensor([len(t) for t in targets], dtype=torch.long).to(device)
    targets_flat = torch.cat(targets).to(device)
    
    logger.info("Starting overfit training...")
    
    for i in range(500):
        optimizer.zero_grad()
        
        logits = model(kps, lengths)
        logits = logits.permute(1, 0, 2)
        log_probs = nn.functional.log_softmax(logits, dim=2)
        
        loss = criterion(log_probs, targets_flat, lengths, target_lengths)
        
        loss.backward()
        optimizer.step()
        
        if i % 10 == 0:
            # Decode first sample
            pred_tokens = torch.argmax(log_probs[:, 0, :], dim=1)
            pred_text = decode_text(pred_tokens)
            logger.info(f"Iter {i}: Loss={loss.item():.4f} | Pred: '{pred_text}'")
            
        if loss.item() < 0.01:
            logger.info("Converged!")
            break

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/training.yaml")
    args = parser.parse_args()
    overfit_batch(args.config)
