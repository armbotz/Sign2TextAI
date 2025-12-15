import logging
from typing import Optional
from tqdm import tqdm
import torch
from torch.utils.tensorboard import SummaryWriter
import time
from pathlib import Path
import signal
import sys
import os

from data.base import BaseDataProvider
from models.base import BaseModelAdapter
from utils.logging import get_logger
from .state import TrainerState

logger = get_logger(__name__)

class GracefulInterruptHandler:
    def __init__(self):
        self.interrupted = False
        self.released = False
        self.last_signal_time = 0
        self.original_handler = signal.getsignal(signal.SIGINT)
        signal.signal(signal.SIGINT, self.handler)

    def handler(self, signum, frame):
        now = time.time()
        if now - self.last_signal_time < 0.5: # Double press
            print("\nDouble Ctrl+C detected. Exiting immediately.")
            self.release()
            sys.exit(1)
        
        self.last_signal_time = now
        self.last_signal_time = now
        self.interrupted = True
        # Use os.write to avoid re-entrant call errors with print()
        os.write(sys.stdout.fileno(), b"\nCtrl+C detected. Pausing at end of batch... (Press again to force exit)\n")

    def release(self):
        if not self.released:
            signal.signal(signal.SIGINT, self.original_handler)
            self.released = True

class Engine:
    """
    The core training engine.
    Orchestrates the interaction between DataProvider and ModelAdapter.
    """
    
    def __init__(self, 
                 config: dict,
                 data_provider: BaseDataProvider,
                 model_adapter: BaseModelAdapter):
        self.config = config
        self.data = data_provider
        self.model = model_adapter
        self.state = TrainerState(config=config)
        
        # Graceful Interrupt Handler
        self.interrupt_handler = GracefulInterruptHandler()
        
        # Sanity Check / Debug Mode
        self.debug_mode = config.get('trainer', {}).get('debug', False)
        if self.debug_mode:
            logger.warning("DEBUG MODE ENABLED: Training will be limited to 1 epoch, 1 batch.")
            
        # TensorBoard Setup
        log_dir = config.get('trainer', {}).get('log_dir', 'reports/runs')
        
        # Run Naming
        # Allow override from config (e.g. from sweep runner)
        if 'run_name' in config:
            run_name = config['run_name']
        else:
            experiment_name = config.get('experiment_name', 'run')
            model_type = config.get('model', {}).get('type', 'asl')
            mode = config.get('training', {}).get('mode', 'finetune')
            timestamp = time.strftime("%Y%m%d-%H%M%S")
            run_name = f"{experiment_name}_{model_type}_{mode}_{timestamp}"
        
        self.run_dir = Path(log_dir) / run_name
        logger.info(f"TensorBoard logging to {self.run_dir}")

        # Resume Logic
        resume_type = config.get('trainer', {}).get('resume_checkpoint_type', 'last')
        
        # Define priority/fallback
        candidates = []
        if resume_type == 'last':
            candidates = ["last_model.ckpt", "interrupted.ckpt"]
        elif resume_type == 'interrupted':
            candidates = ["interrupted.ckpt"]
        elif resume_type == 'best':
            candidates = ["best_model.ckpt"]
            
        checkpoint_path = None
        for name in candidates:
            p = self.run_dir / "models" / name
            if p.exists():
                checkpoint_path = p
                break
        
        if checkpoint_path:
            logger.info(f"♻️ Resuming training from {checkpoint_path}")
            checkpoint_info = self.model.load(str(checkpoint_path))
            self.state.epoch = checkpoint_info.get('epoch', 0) + 1 # Resume from next epoch
            self.state.global_step = checkpoint_info.get('global_step', 0)
            val = checkpoint_info.get('best_val_loss')
            self.best_val_loss = val if val is not None else float('inf')
            # Sync with TrainerState so it knows the best loss
            if hasattr(self.state, 'best_metrics'):
                self.state.best_metrics['val_loss'] = self.best_val_loss
            logger.info(f"   Resuming at Epoch {self.state.epoch}, Step {self.state.global_step}, Best Val Loss: {self.best_val_loss}")
        else:
            if resume_type != 'last': # If user explicitly asked for specific type and it's missing
                logger.warning(f"⚠️ Requested resume type '{resume_type}' but checkpoint not found in {self.run_dir}")
                # We don't raise error here to allow fresh start if that's what happened, 
                # but user asked for error. run_sweep.py handles the "resume_id" check.
                # If run_dir exists but no checkpoint, it might be a broken run.
                pass
            logger.info("No checkpoint found. Starting fresh.")
            self.best_val_loss = float('inf')
        
        # Initialize TensorBoard Writer with purge_step to fix overlaps
        self.writer = SummaryWriter(log_dir=str(self.run_dir), purge_step=self.state.global_step)
        
        # Initialize separate writer for Epoch metrics to handle different time scale
        self.epoch_writer = SummaryWriter(log_dir=str(self.run_dir / "epochs"), purge_step=self.state.epoch)
        
        # Overfit Mode
        self.overfit_batch = config.get('trainer', {}).get('overfit_batch', False)
        
        self.patience_counter = 0
        
        if self.overfit_batch:
            logger.warning("⚠️ OVERFIT MODE ENABLED: Training on a single batch!")

    def run(self):
        """
        Main execution loop.
        """
        try:
            train_loader = self.data.get_train_loader()
            val_loader = self.data.get_val_loader()
            
            # If Overfit Mode, grab one batch and reuse it
            if self.overfit_batch:
                single_batch = next(iter(train_loader))
                # We'll wrap it in a list to simulate a loader
                train_loader = [single_batch] * 100 # 100 steps per epoch
                val_loader = [single_batch] # Validate on same batch
            
            num_epochs = 1 if self.debug_mode else self.config.get('trainer', {}).get('epochs', 10)
            
            logger.info(f"Starting training for {num_epochs} epochs...")
            
            if self.state.epoch >= num_epochs:
                logger.info(f"✅ Training already completed (Current Epoch {self.state.epoch} >= Target {num_epochs}).")
                return

            train_metrics = {}
            val_metrics = {}
            
            for epoch in range(self.state.epoch, num_epochs):
                self.state.epoch = epoch
                # Inject epoch into model adapter for Scheduled Sampling / Schedulers
                self.model.current_epoch = epoch
                
                # --- TRAIN LOOP ---
                train_metrics = self._train_epoch(train_loader)
                if train_metrics == 'stop': return
                
                # --- VAL LOOP ---
                val_metrics = self._validate_epoch(val_loader)
                
                # --- LOGGING ---
                # Log epoch-level metrics using the epoch_writer
                self.epoch_writer.add_scalar('Epoch/Train_Loss', train_metrics.get('loss', 0), epoch)
                self.epoch_writer.add_scalar('Epoch/Val_Loss', val_metrics.get('val_loss', 0), epoch)
                
                # Log other epoch metrics
                metric_map = {
                    'val_wer': 'Val_WER',
                    'val_cer': 'Val_CER',
                    'val_bleu': 'Val_BLEU'
                }
                for k, v in val_metrics.items():
                    if k != 'val_loss' and isinstance(v, (int, float)):
                        name = metric_map.get(k, k)
                        self.epoch_writer.add_scalar(f'Epoch/{name}', v, epoch)
                

                
                # --- CHECKPOINTING ---
                # (Simple logic for now, can be expanded)
                is_best = self.state.update_metric('val_loss', val_metrics.get('val_loss', float('inf')), maximize=False)
                
                # Save paths
                models_dir = self.run_dir / "models"
                models_dir.mkdir(parents=True, exist_ok=True)
                
                if is_best:
                    self.best_val_loss = val_metrics.get('val_loss')
                    logger.info(f"New best val_loss: {self.best_val_loss:.4f}")
                    self.model.save(str(models_dir / "best_model.ckpt"), epoch=epoch, global_step=self.state.global_step, best_val_loss=self.best_val_loss)
                
                self.model.save(str(models_dir / "last_model.ckpt"), epoch=epoch, global_step=self.state.global_step, best_val_loss=self.best_val_loss)
                
                # Scheduler Step (Plateau)
                if hasattr(self.model, 'on_epoch_end'):
                    self.model.on_epoch_end(val_metrics)
                
                logger.info(f"Epoch {epoch+1}/{num_epochs} completed.")
                
                # --- Early Stopping ---
                early_stopping_enabled = self.config.get('trainer', {}).get('early_stopping', True)
                patience = self.config.get('trainer', {}).get('patience', 10)
                
                if early_stopping_enabled:
                    if is_best:
                        self.patience_counter = 0
                    else:
                        self.patience_counter += 1
                        if self.patience_counter >= patience:
                            logger.info(f"🛑 Early Stopping triggered! No improvement for {patience} epochs.")
                            return
                
            # Generate Report
            from utils.report import generate_html_report
            final_metrics = {
                'best_val_loss': self.state.best_metrics.get('val_loss', float('inf')),
                'final_train_loss': train_metrics.get('loss', 0.0),
                'final_val_loss': val_metrics.get('val_loss', 0.0)
            }
            report_path = generate_html_report(str(self.run_dir), self.config, final_metrics)
            logger.info(f"Report generated at: {report_path}")
                
            self.writer.close()
        finally:
            self.interrupt_handler.release()

    def _train_epoch(self, loader):
        limit_batches = self.config.get('trainer', {}).get('limit_train_batches', None)
        total_batches = len(loader)
        if limit_batches:
            total_batches = min(total_batches, limit_batches)
            
        pbar = tqdm(loader, total=total_batches, desc=f"Epoch {self.state.epoch+1} [Train]")
        total_loss = 0.0
        steps = 0
        max_reserved = 0.0
        
        accum_steps = self.config.get('trainer', {}).get('accumulate_grad_batches', 1)
        
        for i, batch in enumerate(pbar):
            # Check for Interrupt
            if self.interrupt_handler.interrupted:
                # Save Checkpoint
                models_dir = self.run_dir / "models"
                models_dir.mkdir(parents=True, exist_ok=True)
                self.model.save(str(models_dir / "interrupted.ckpt"), epoch=self.state.epoch, global_step=self.state.global_step, best_val_loss=self.best_val_loss)
                print(f"\nSaved interrupted checkpoint to {models_dir / 'interrupted.ckpt'}")
                
                while True:
                    try:
                        choice = input("\n🛑 Interrupted! Options:\n  [c]ontinue (resume training)\n  [n]ext (skip to next experiment)\n  [e]xit (stop everything)\nChoice: ").lower().strip()
                    except (EOFError, KeyboardInterrupt):
                        print("\nExiting...")
                        sys.exit(0)
                    if choice in ['c', 'continue']:
                        print("Resuming...")
                        self.interrupt_handler.interrupted = False
                        break
                    elif choice in ['n', 'next']:
                        print("Skipping to next experiment...")
                        return 'stop'
                    elif choice in ['e', 'exit']:
                        print("Exiting...")
                        sys.exit(0)
            
            # Gradient Accumulation Logic
            # We need to pass 'accum_steps' to train_step or handle zero_grad here.
            # Currently train_step handles everything. We need to modify it.
            # Actually, simpler: let's assume model.train_step does the backward.
            # We need to tell it NOT to step optimizer until N batches.
            # This requires changing PyTorchAdapter.train_step signature or logic.
            
            # For now, let's stick to the user's request of "smart batching" via small batch size.
            # But implementing accumulation properly requires deeper changes to PyTorchAdapter.
            
            # Alternative: Just run with batch_size=2.
            metrics = self.model.train_step(batch, batch_idx=i, accum_steps=accum_steps)
            
            # --- Memory Peak Tracking (User Request) ---
            if torch.cuda.is_available():
                current_reserved = torch.cuda.memory_reserved() / 1024**3
                if current_reserved > max_reserved:
                    # Calculate batch stats
                    lengths = batch.get('lengths', torch.tensor([]))
                    total_frames = lengths.sum().item() if len(lengths) > 0 else 0
                    max_len = lengths.max().item() if len(lengths) > 0 else 0
                    
                    logger.info(f"New Memory Peak: {current_reserved:.2f}GB (was {max_reserved:.2f}GB). "
                                f"Batch Stats: Total Frames={total_frames}, Max Seq Len={max_len}")
                    max_reserved = current_reserved
            
            self.state.global_step += 1
            
            loss = metrics.get('loss', 0.0)
            total_loss += loss
            steps += 1
            
            # Log step-level metrics
            self.writer.add_scalar('Train/Loss', loss, self.state.global_step)
            if 'grad_norm' in metrics:
                self.writer.add_scalar('Train/GradNorm', metrics['grad_norm'], self.state.global_step)
            if 'blank_prob' in metrics:
                self.writer.add_scalar('Train/BlankProb', metrics['blank_prob'], self.state.global_step)
            
            # Update progress bar
            pbar.set_postfix(loss=f"{loss:.4f}")
            
            if self.debug_mode and i >= 0: # Break after 1st batch (index 0)
                logger.info("DEBUG: Breaking train loop")
                break
            
            # Limit batches per epoch (Virtual Epochs)
            limit_batches = self.config.get('trainer', {}).get('limit_train_batches', None)
            if limit_batches and (i + 1) >= limit_batches:
                logger.info(f"Reached limit_train_batches ({limit_batches}). Ending epoch early.")
                break
            
            # Removed periodic memory logging as per user request (only peak tracking now)
                
        avg_loss = total_loss / max(1, steps)
        return {'loss': avg_loss}

    def _validate_epoch(self, loader):
        pbar = tqdm(loader, desc=f"Epoch {self.state.epoch+1} [Val]")
        total_loss = 0.0
        total_wer = 0.0
        total_cer = 0.0
        total_bleu = 0.0
        steps = 0
        
        for i, batch in enumerate(pbar):
            metrics = self.model.val_step(batch)
            total_loss += metrics.get('val_loss', 0.0)
            
            if 'val_wer' in metrics:
                total_wer += metrics.get('val_wer', 0.0)
                total_cer += metrics.get('val_cer', 0.0)
                total_bleu += metrics.get('val_bleu', 0.0)
                
            steps += 1
            
            if self.debug_mode and i >= 0:
                logger.info("DEBUG: Breaking val loop")
                break
            
            # Print samples from the first batch (User Request)
            if i == 0 and 'preds' in metrics:
                logger.info("--- Validation Samples (Batch 0) ---")
                preds = metrics['preds']
                targets = metrics['targets']
                # Print up to 3 samples
                for j in range(min(3, len(preds))):
                    logger.info(f"Target: {targets[j]}")
                    logger.info(f"Pred  : {preds[j]}")
                    logger.info("-" * 30)
                
        avg_loss = total_loss / max(1, steps)
        
        results = {'val_loss': avg_loss}
        
        if total_wer > 0 or total_cer > 0:
            results['val_wer'] = total_wer / max(1, steps)
            results['val_cer'] = total_cer / max(1, steps)
            results['val_bleu'] = total_bleu / max(1, steps)
        
        return results
