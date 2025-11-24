import argparse
import torch
import logging
import sys
import random
from pathlib import Path

from .config import load_config
from .dataset import get_dataloaders
from .models.baseline import ASLModel
from .train import decode_text, VOCAB, BLANK_IDX

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)

def predict(config_path: str, checkpoint_path: str, num_samples: int = 5):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    
    # Load Config
    cfg = load_config(config_path)
    
    # Load Data (Validation set only for prediction)
    # We only need val_loader
    _, val_loader = get_dataloaders(cfg.__dict__)
    
    # Load Model
    num_classes = len(VOCAB) + 1
    model = ASLModel(
        num_classes=num_classes,
        input_dim=1629,
        hidden_dim=cfg.training['hidden_dim'],
        num_layers=cfg.training['num_layers']
    ).to(device)
    
    if not os.path.exists(checkpoint_path):
        logger.error(f"Checkpoint not found: {checkpoint_path}")
        return

    logger.info(f"Loading checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    logger.info("-" * 80)
    logger.info(f"Running inference on {num_samples} samples...")
    logger.info("-" * 80)
    
    samples_processed = 0
    with torch.no_grad():
        for batch in val_loader:
            kps = batch['keypoints'].to(device)
            lengths = batch['lengths'].to(device)
            texts = batch['texts']
            
            logits = model(kps, lengths)
            # (B, T, C) -> (T, B, C) for consistency with train loop, 
            # but actually for argmax we want (B, T, C) or (T, B, C) depending on dim.
            # Model output is (B, T, C).
            
            # Logits: (B, T, C)
            log_probs = torch.nn.functional.log_softmax(logits, dim=2)
            
            # Greedy Decode
            pred_tokens = torch.argmax(log_probs, dim=2) # (B, T)
            
            for i in range(len(texts)):
                if samples_processed >= num_samples:
                    return
                
                target = texts[i]
                pred = decode_text(pred_tokens[i]) # (T,)
                
                logger.info(f"Target:    {target}")
                logger.info(f"Predicted: {pred}")
                logger.info("-" * 80)
                
                samples_processed += 1

if __name__ == "__main__":
    import os
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/training.yaml")
    parser.add_argument("--checkpoint", default="data/models/best.ckpt")
    parser.add_argument("--samples", type=int, default=5)
    args = parser.parse_args()
    
    predict(args.config, args.checkpoint, args.samples)
