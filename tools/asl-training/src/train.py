import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from pathlib import Path
import logging
import sys
import time
from tqdm import tqdm
import numpy as np
import os

from .config import load_config
from .dataset import get_dataloaders
from .models import create_model
from .metrics import calculate_cer, calculate_wer


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)

# Character Map (Simple A-Z 0-9 space)
VOCAB = " abcdefghijklmnopqrstuvwxyz0123456789.,!?'"
CHAR_TO_IDX = {c: i + 1 for i, c in enumerate(VOCAB)} # 0 is reserved for CTC Blank
IDX_TO_CHAR = {i + 1: c for i, c in enumerate(VOCAB)}
BLANK_IDX = 0

def encode_text(text: str) -> torch.Tensor:
    return torch.tensor([CHAR_TO_IDX.get(c.lower(), 0) for c in text], dtype=torch.long)

def decode_text(tokens: torch.Tensor) -> str:
    # Simple greedy decode
    # tokens: (Time,)
    res = []
    prev = -1
    for t in tokens:
        t = t.item()
        if t != BLANK_IDX and t != prev:
            res.append(IDX_TO_CHAR.get(t, ''))
        prev = t
    return "".join(res)

def save_checkpoint(model, optimizer, epoch, val_loss, path: str, model_type: str):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'val_loss': val_loss,
        'model_type': model_type
    }, path)
    logger.info(f"Saved checkpoint to {path}")

def train(config_path: str, args=None):
    # 1. Strict CUDA Check
    if not torch.cuda.is_available():
        logger.error("CUDA is NOT available. Aborting training as requested.")
        sys.exit(1)
        
    device = torch.device("cuda")
    logger.info(f"Using device: {device} ({torch.cuda.get_device_name(0)})")
    
    # 2. Load Config & Data
    cfg = load_config(config_path)
    
    # Apply overrides
    if args and args.data_root:
        logger.info(f"Overriding data_root: {args.data_root}")
        cfg.data_root = args.data_root
        
    train_loader, val_loader = get_dataloaders(cfg.__dict__) # Hack: pass dict
    
    # 3. Model Setup
    num_classes = len(VOCAB) + 1 # +1 for Blank
    model = create_model(cfg.__dict__, num_classes).to(device)
    model_type = cfg.model.get('type', 'baseline')
    
    logger.info(f"Created {model_type.upper()} model")
    
    optimizer = optim.AdamW(model.parameters(), lr=cfg.training['lr'])
    criterion = nn.CTCLoss(blank=BLANK_IDX, zero_infinity=True)
    
    # Logging
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    log_dir = f"runs/{model_type}_{timestamp}"
    writer = SummaryWriter(log_dir=log_dir)
    logger.info(f"TensorBoard logging to {log_dir}")
    
    # Resume Logic
    start_epoch = 0
    best_val_loss_alltime = float('inf')
    best_val_loss_currun = float('inf')
    
    # Check for best_alltime to initialize best_val_loss_alltime
    best_alltime_path = os.path.join(cfg.data_root, 'models', f'{model_type}_best_alltime.ckpt')
    if os.path.exists(best_alltime_path):
        try:
            ckpt = torch.load(best_alltime_path)
            best_val_loss_alltime = ckpt.get('val_loss', float('inf'))
            logger.info(f"Found previous best all-time loss: {best_val_loss_alltime:.4f}")
        except:
            pass

    if cfg.training.get('resume_from'):
        ckpt_path = cfg.training['resume_from']
        if os.path.exists(ckpt_path):
            logger.info(f"Resuming from {ckpt_path}")
            checkpoint = torch.load(ckpt_path)
            
            # Check architecture match
            ckpt_model_type = checkpoint.get('model_type', 'baseline')
            if ckpt_model_type != model_type:
                logger.warning(f"Architecture mismatch! Config: {model_type}, Ckpt: {ckpt_model_type}")
                logger.warning("Attempting to load anyway (keys might mismatch)...")
            
            model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            start_epoch = checkpoint['epoch'] + 1
        else:
            logger.warning(f"Checkpoint {ckpt_path} not found, starting from scratch")

    num_epochs = cfg.training['epochs']
    if args and args.dry_run:
        num_epochs = 1
        logger.info("DRY RUN MODE: Training for 1 epoch, 1 batch only.")

    logger.info(f"Starting training for {num_epochs} epochs")
    
    total_start_time = time.time()
    global_step = 0
    
    try:
        for epoch in range(start_epoch, num_epochs):
            epoch_start_time = time.time()
            model.train()
            total_loss = 0
            
            # Training Loop
            pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}")
            batch_idx = 0
            
            # Snapshot for metrics
            last_train_log_probs = None
            last_train_texts = None
            
            for batch in pbar:
                optimizer.zero_grad()
                
                kps = batch['keypoints'].to(device)
                lengths = batch['lengths'].to(device)
                texts = batch['texts']
                
                # Prepare targets
                targets = [encode_text(t) for t in texts]
                target_lengths = torch.tensor([len(t) for t in targets], dtype=torch.long).to(device)
                targets_flat = torch.cat(targets).to(device)
                
                # Forward
                logits = model(kps, lengths)
                
                # CTC Loss expects (T, N, C)
                logits = logits.permute(1, 0, 2)
                log_probs = nn.functional.log_softmax(logits, dim=2)
                
                loss = criterion(log_probs, targets_flat, lengths, target_lengths)
                
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
                pbar.set_postfix({'loss': loss.item()})
                
                # Capture for metrics
                last_train_log_probs = log_probs.detach()
                last_train_texts = texts
                
                # Log step
                global_step += 1
                writer.add_scalar('Train/Loss', loss.item(), global_step)
                batch_idx += 1
                
                if args and args.dry_run:
                    logger.info("DRY RUN: Breaking training loop after 1 batch.")
                    break
                
            avg_train_loss = total_loss / max(1, batch_idx)
            
            # Calculate Train Metrics (Snapshot of last batch)
            train_cer = 0.0
            train_wer = 0.0
            if last_train_log_probs is not None:
                # log_probs: (T, B, C) -> argmax -> (T, B)
                pred_tokens = torch.argmax(last_train_log_probs, dim=2)
                batch_size = len(last_train_texts)
                
                for i in range(batch_size):
                    raw_pred = pred_tokens[:, i]
                    pred_text = decode_text(raw_pred)
                    target_text = last_train_texts[i]
                    train_cer += calculate_cer(target_text, pred_text)
                    train_wer += calculate_wer(target_text, pred_text)
                
                train_cer /= max(1, batch_size)
                train_wer /= max(1, batch_size)
                
                writer.add_scalar('Train/CER', train_cer, global_step)
                writer.add_scalar('Train/WER', train_wer, global_step)

            epoch_duration = time.time() - epoch_start_time
            logger.info(f"Epoch {epoch+1} Train Loss: {avg_train_loss:.4f} | CER: {train_cer:.4f} | WER: {train_wer:.4f} | Time: {epoch_duration:.2f}s")
            
            # Validation (Run every 5 epochs or last epoch)
            avg_val_loss = float('inf')
            if (epoch + 1) % 5 == 0 or (epoch + 1) == num_epochs or (args and args.dry_run):
                model.eval()
                val_loss = 0
                val_batches = 0
                total_cer = 0.0
                total_wer = 0.0
                total_samples = 0
                
                with torch.no_grad():
                    for batch in val_loader:
                        kps = batch['keypoints'].to(device)
                        lengths = batch['lengths'].to(device)
                        texts = batch['texts']
                        batch_size = len(texts)
                        
                        targets = [encode_text(t) for t in texts]
                        target_lengths = torch.tensor([len(t) for t in targets], dtype=torch.long).to(device)
                        targets_flat = torch.cat(targets).to(device)
                        
                        logits = model(kps, lengths)
                        logits = logits.permute(1, 0, 2)
                        log_probs = nn.functional.log_softmax(logits, dim=2)
                        
                        loss = criterion(log_probs, targets_flat, lengths, target_lengths)
                        val_loss += loss.item()
                        val_batches += 1
                        
                        # Calculate Metrics
                        pred_tokens = torch.argmax(log_probs, dim=2) # (T, B)
                        
                        for i in range(batch_size):
                            raw_pred = pred_tokens[:, i] # (T,)
                            pred_text = decode_text(raw_pred)
                            target_text = texts[i]
                            
                            total_cer += calculate_cer(target_text, pred_text)
                            total_wer += calculate_wer(target_text, pred_text)
                            total_samples += 1
                        
                        # Decode first sample for sanity check
                        if val_batches == 1:
                            raw_pred = pred_tokens[:, 0]
                            pred_text = decode_text(raw_pred)
                            logger.info(f"Val Sample: '{texts[0]}' -> '{pred_text}'")
                            
                        if args and args.dry_run:
                            logger.info("DRY RUN: Breaking validation loop after 1 batch.")
                            break
                            
                avg_val_loss = val_loss / max(1, val_batches)
                avg_cer = total_cer / max(1, total_samples)
                avg_wer = total_wer / max(1, total_samples)
                
                logger.info(f"Epoch {epoch+1} Val Loss: {avg_val_loss:.4f} | CER: {avg_cer:.4f} | WER: {avg_wer:.4f}")
                writer.add_scalar('Val/Loss', avg_val_loss, global_step)
                writer.add_scalar('Val/CER', avg_cer, global_step)
                writer.add_scalar('Val/WER', avg_wer, global_step)
                
                # Checkpointing Strategy
                models_dir = os.path.join(cfg.data_root, 'models')
            
                # 1. Last
                save_checkpoint(model, optimizer, epoch, avg_val_loss, 
                          os.path.join(models_dir, f'{model_type}_last.ckpt'), model_type)
            
                # 2. Best Current Run
                if avg_val_loss < best_val_loss_currun:
                    best_val_loss_currun = avg_val_loss
                    save_checkpoint(model, optimizer, epoch, avg_val_loss, 
                                  os.path.join(models_dir, f'{model_type}_best_currun.ckpt'), model_type)
                    logger.info(f"New best for this run: {best_val_loss_currun:.4f}")

                # 3. Best All Time
                if avg_val_loss < best_val_loss_alltime:
                    best_val_loss_alltime = avg_val_loss
                    save_checkpoint(model, optimizer, epoch, avg_val_loss, 
                                  os.path.join(models_dir, f'{model_type}_best_alltime.ckpt'), model_type)
                    logger.info(f"New ALL-TIME best: {best_val_loss_alltime:.4f}")
            

    except KeyboardInterrupt:
        logger.info("Training interrupted by user")
        save_checkpoint(model, optimizer, epoch, 0.0, 
                      os.path.join(cfg.data_root, 'models', f'{model_type}_interrupted.ckpt'), model_type)
        
    except Exception as e:
        logger.error(f"Crash detected: {e}")
        save_checkpoint(model, optimizer, epoch, 0.0, 
                      os.path.join(cfg.data_root, 'models', f'{model_type}_crash.ckpt'), model_type)
        raise e
        
    finally:
        total_duration = time.time() - total_start_time
        logger.info(f"Total training time: {total_duration:.2f}s")
        writer.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--dry-run", action="store_true", help="Run a single batch for sanity check")
    parser.add_argument("--data_root", help="Override data_root from config")
    args = parser.parse_args()
    
    train(args.config, args)
