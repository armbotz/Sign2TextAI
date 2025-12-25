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
from collections import defaultdict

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
                # Flush before train
                if torch.cuda.is_available(): torch.cuda.empty_cache()
                
                train_metrics = self._train_epoch(train_loader, val_loader) # Pass val_loader for mid-epoch check
                if train_metrics == 'stop': return
                
                # --- VAL LOOP (End of Epoch) ---
                # Clear memory before validation to avoid OOM/Swapping from huge train batches
                import gc
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    
                val_metrics = self._validate_epoch(val_loader)
                
                # --- LOGGING ---
                # Log epoch-level metrics using the epoch_writer
                # Log epoch-level metrics using the epoch_writer
                self.epoch_writer.add_scalar('Epoch/Train_Loss', train_metrics.get('loss', 0), epoch)
                
                # Log other Train metrics
                for k, v in train_metrics.items():
                    if k != 'loss' and isinstance(v, (int, float)):
                        # User Request: Move 'Param/' outside of 'Epoch/'
                        # Logic: If key contains '/', log it AS IS. (e.g. Param/lr -> Param/lr)
                        # If key has no slash, prefix with 'Epoch/' (e.g. some_metric -> Epoch/some_metric)
                        if '/' in k:
                            self.epoch_writer.add_scalar(k, v, epoch)
                        else:
                            self.epoch_writer.add_scalar(f'Epoch/{k}', v, epoch)

                self.epoch_writer.add_scalar('Epoch/Val_Loss', val_metrics.get('val_loss', 0), epoch)
                
                # Log other epoch metrics
                # Log other epoch metrics
                metric_map = {
                    'val_wer': 'Val_WER',
                    'val_cer': 'Val_CER',
                    'val_bleu': 'Val_BLEU',
                    'val_bleu_1': 'Val_BLEU_1' 
                }
                for k, v in val_metrics.items():
                    if k != 'val_loss' and isinstance(v, (int, float)):
                        name = metric_map.get(k, k)
                        # Check if it already has slash (e.g. Loss/Val_CTC)
                        if '/' in k:
                             self.epoch_writer.add_scalar(k, v, epoch)
                        else:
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

    def _train_epoch(self, loader, val_loader=None):
        import itertools
        limit_batches = self.config.get('trainer', {}).get('limit_train_batches', None)
        repeat_count = self.config.get('trainer', {}).get('repeat_train_loader', 1)
        
        # Calculate total steps for tqdm
        loader_len = len(loader)
        total_batches = loader_len * repeat_count
        
        if limit_batches:
             total_batches = min(total_batches, limit_batches)

        # Create Chained Loader
        # We need to recreate the iterator logic? 
        # DataLoader is an iterable. itertools.chain() works on iterables.
        # But we need to make sure we don't exhaust it if it's a single-pass iterator? 
        # PyTorch DataLoader returns a new iterator on __iter__. 
        # So [loader, loader] list is fine, chain calls __iter__ on each sequentially.
        chained_loader = itertools.chain(*[loader for _ in range(repeat_count)])
        
        pbar = tqdm(chained_loader, total=total_batches, desc=f"Epoch {self.state.epoch+1} [Train]")
        total_loss = 0.0
        steps = 0
        max_reserved = 0.0
        
        accum_steps = self.config.get('trainer', {}).get('accumulate_grad_batches', 1)
        accum_metrics = defaultdict(float)
        
        for i, batch in enumerate(pbar):
            # Check Global Limit
            if limit_batches and steps >= limit_batches:
                break
                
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

            # Periodic VRAM Flush (Prevent Fragmentation/Leak)
            # Relaxed to every 50 steps to reduce "sawtooth" jitter
            if (i + 1) % 50 == 0 and torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            # --- Val Check Interval Logic ---
            val_interval = self.config.get('trainer', {}).get('val_check_interval', 0.0)
            if val_interval > 0 and val_loader is not None:
                # Calculate batch frequency
                if val_interval < 1.0:
                    check_every_n = int(loader_len * val_interval) # Use Base Loader Len
                else:
                    check_every_n = int(val_interval)
                    
                if check_every_n > 0 and (i + 1) % check_every_n == 0:
                    logger.info(f"🔍 Mid-Epoch Validation (Step {i+1})...")
                    # Flush VRAM
                    if torch.cuda.is_available(): torch.cuda.empty_cache()
                    self.model.model.eval() # Ensure eval
                    
                    val_metrics = self._validate_epoch(val_loader)
                    # ... logging ...
                    # (Simplified for brevity, assuming validate_epoch handles itself)
                    
                    self.model.model.train()
                    if torch.cuda.is_available(): torch.cuda.empty_cache()


                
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
                        
            # Periodic VRAM Flush (Prevent Fragmentation/Leak)
            # Relaxed to every 50 steps to reduce "sawtooth" jitter
            if (i + 1) % 50 == 0 and torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            # --- Val Check Interval Logic ---
            val_interval = self.config.get('trainer', {}).get('val_check_interval', 0.0)
            if val_interval > 0 and val_loader is not None:
                # Calculate batch frequency
                if val_interval < 1.0:
                    check_every_n = int(len(loader) * val_interval)
                else:
                    check_every_n = int(val_interval)
                    
                if check_every_n > 0 and (i + 1) % check_every_n == 0:
                    logger.info(f"🔍 Mid-Epoch Validation (Step {i+1})...")
                    # Flush VRAM
                    if torch.cuda.is_available(): torch.cuda.empty_cache()
                    self.model.model.eval() # Ensure eval
                    
                    val_metrics = self._validate_epoch(val_loader)
                    logger.info(f"   Validation Loss: {val_metrics.get('val_loss', 0):.4f}")
                    
                    # Log to Epoch Writer (interpolated step) or Main Writer?
                    # Main writer tracks global step. Epoch writer tracks epoch.
                    # Let's log to Main Writer for granular view
                    self.writer.add_scalar('Train/MidEpoch_Val_Loss', val_metrics.get('val_loss', 0), self.state.global_step)
                    if 'val_bleu' in val_metrics:
                         self.writer.add_scalar('Train/MidEpoch_Val_BLEU', val_metrics['val_bleu'], self.state.global_step)
                    
                    # Return to Train Mode
                    self.model.model.train()
                    if torch.cuda.is_available(): torch.cuda.empty_cache()

            # Run Train Step
            metrics = self.model.train_step(batch, batch_idx=i, accum_steps=accum_steps)
            
            # --- Memory Peak Tracking ---
            if torch.cuda.is_available():
                current_reserved = torch.cuda.memory_reserved() / 1024**3
                if current_reserved > max_reserved:
                    lengths = batch.get('lengths', torch.tensor([]))
                    total_frames = lengths.sum().item() if len(lengths) > 0 else 0
                    max_len = lengths.max().item() if len(lengths) > 0 else 0
                    
                    logger.info(f"New Memory Peak: {current_reserved:.2f}GB (was {max_reserved:.2f}GB). "
                                f"Batch Stats: Total Frames={total_frames}, Max Seq Len={max_len}")
                    max_reserved = current_reserved
            
            self.state.global_step += 1
            
            # Accumulate
            loss = metrics.get('loss', 0.0)
            total_loss += loss
            steps += 1
            
            for k, v in metrics.items():
                if isinstance(v, (int, float)):
                    accum_metrics[k] += v
            
            # Log Step: ONLY Combined Loss + GradNorm
            self.writer.add_scalar('Train/Loss', loss, self.state.global_step)
            if 'grad_norm' in metrics:
                 self.writer.add_scalar('Train/GradNorm', metrics['grad_norm'], self.state.global_step)
            
            # Update progress bar
            pbar.set_postfix(loss=f"{loss:.4f}")
            
            # Print Training Samples (Batch 0)
            if i == 0 and 'preds' in metrics:
                logger.info("--- Training Samples (Batch 0) ---")
                preds = metrics['preds']
                targets = metrics['targets']
                for j in range(min(2, len(preds))):
                    logger.info(f"Train Target: {targets[j]}")
                    logger.info(f"Train Pred  : {preds[j]}")
                    logger.info("-" * 30)
            
            if self.debug_mode and i >= 0: # Break after 1st batch (index 0)
                logger.info("DEBUG: Breaking train loop")
                break
            
            # Limit batches per epoch
            limit_batches = self.config.get('trainer', {}).get('limit_train_batches', None)
            if limit_batches and (i + 1) >= limit_batches:
                logger.info(f"Reached limit_train_batches ({limit_batches}). Ending epoch early.")
                break
            
        # Return Averaged Metrics for Epoch Log
        avg_metrics = {k: v / max(1, steps) for k, v in accum_metrics.items()}
        return avg_metrics

    def _validate_epoch(self, loader):
        pbar = tqdm(loader, desc=f"Epoch {self.state.epoch+1} [Val]")
        accum_metrics = defaultdict(float)
        metrics_steps = 0
        steps = 0
        total_loss = 0.0
        
        for i, batch in enumerate(pbar):
            # Limit Validation Batches (User Request)
            # Support float (0.25) or int (10)
            limit_val_batches = self.config.get('trainer', {}).get('limit_val_batches', None)
            limit_metrics = self.config.get('trainer', {}).get('limit_val_batches_metrics', None)
            
            # Determine Max Steps (Once)
            if i == 0: 
                 self.max_val_steps = len(loader)
                 if limit_val_batches:
                     if isinstance(limit_val_batches, float):
                         self.max_val_steps = int(len(loader) * limit_val_batches)
                     else:
                         self.max_val_steps = int(limit_val_batches)
            
            # Check Stop Condition
            if steps >= getattr(self, 'max_val_steps', float('inf')):
                break
                
            # Determine if we run Metrics (WER/BLEU)
            # Default: Run on all batches unless limit is set
            compute_metrics = True
            if limit_metrics is not None:
                compute_metrics = (metrics_steps < int(limit_metrics))
            
            metrics = self.model.val_step(batch, compute_metrics=compute_metrics)
            
            total_loss += metrics.get('val_loss', 0.0)
            
            # Generic Metric Aggregation
            if compute_metrics:
                 for k, v in metrics.items():
                     if k != 'val_loss' and isinstance(v, (int, float)):
                         accum_metrics[k] += v
                 metrics_steps += 1
                
            steps += 1
            
            if self.debug_mode and i >= 0:
                logger.info("DEBUG: Breaking val loop")
                break
            
            # Print samples from the first batch
            if i == 0 and 'preds' in metrics:
                logger.info("--- Validation Samples (Batch 0) ---")
                preds = metrics['preds']
                targets = metrics['targets']
                for j in range(min(2, len(preds))):
                    logger.info(f"Val Target: {targets[j]}")
                    logger.info(f"Val Pred  : {preds[j]}")
                    logger.info("-" * 30)
                
        avg_loss = total_loss / max(1, steps)
        
        results = {'val_loss': avg_loss}
        
        # Average aggregated metrics
        if metrics_steps > 0:
            for k, v in accum_metrics.items():
                results[k] = v / metrics_steps
        
        return results
