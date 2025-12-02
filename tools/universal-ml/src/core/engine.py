import logging
from typing import Optional
from tqdm import tqdm
import torch
from torch.utils.tensorboard import SummaryWriter
import time
from pathlib import Path

from data.base import BaseDataProvider
from models.base import BaseModelAdapter
from utils.logging import get_logger
from .state import TrainerState

logger = get_logger(__name__)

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
        
        # Sanity Check / Debug Mode
        self.debug_mode = config.get('trainer', {}).get('debug', False)
        if self.debug_mode:
            logger.warning("DEBUG MODE ENABLED: Training will be limited to 1 epoch, 1 batch.")
            
        # TensorBoard Setup
        log_dir = config.get('trainer', {}).get('log_dir', 'reports/runs')
        
        # Run Naming
        experiment_name = config.get('experiment_name', 'run')
        model_type = config.get('model', {}).get('type', 'asl')
        mode = config.get('training', {}).get('mode', 'finetune')
        timestamp = time.strftime("%Y%m%d-%H%M%S")
        
        run_name = f"{experiment_name}_{model_type}_{mode}_{timestamp}"
        
        self.run_dir = Path(log_dir) / run_name
        self.writer = SummaryWriter(log_dir=str(self.run_dir))
        logger.info(f"TensorBoard logging to {self.run_dir}")

    def run(self):
        """
        Main execution loop.
        """
        train_loader = self.data.get_train_loader()
        val_loader = self.data.get_val_loader()
        
        num_epochs = 1 if self.debug_mode else self.config.get('trainer', {}).get('epochs', 10)
        
        logger.info(f"Starting training for {num_epochs} epochs...")
        
        for epoch in range(self.state.epoch, num_epochs):
            self.state.epoch = epoch
            
            # --- TRAIN LOOP ---
            train_metrics = self._train_epoch(train_loader)
            
            # --- VAL LOOP ---
            val_metrics = self._validate_epoch(val_loader)
            
            # --- LOGGING ---
            # Log epoch-level metrics
            self.writer.add_scalar('Epoch/Train_Loss', train_metrics.get('loss', 0), epoch)
            self.writer.add_scalar('Epoch/Val_Loss', val_metrics.get('val_loss', 0), epoch)
            
            if 'val_wer' in val_metrics:
                self.writer.add_scalar('Epoch/Val_WER', val_metrics.get('val_wer', 0), epoch)
                self.writer.add_scalar('Epoch/Val_CER', val_metrics.get('val_cer', 0), epoch)
                self.writer.add_scalar('Epoch/Val_BLEU', val_metrics.get('val_bleu', 0), epoch)
            
            # --- CHECKPOINTING ---
            # (Simple logic for now, can be expanded)
            is_best = self.state.update_metric('val_loss', val_metrics.get('val_loss', float('inf')), maximize=False)
            
            # Save paths
            models_dir = self.run_dir / "models"
            models_dir.mkdir(parents=True, exist_ok=True)
            
            if is_best:
                logger.info(f"New best val_loss: {val_metrics.get('val_loss'):.4f}")
                self.model.save(str(models_dir / "best_model.ckpt"))
            
            self.model.save(str(models_dir / "last_model.ckpt"))
            
            logger.info(f"Epoch {epoch+1}/{num_epochs} completed.")
            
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

    def _train_epoch(self, loader):
        pbar = tqdm(loader, desc=f"Epoch {self.state.epoch+1} [Train]")
        total_loss = 0.0
        steps = 0
        
        for i, batch in enumerate(pbar):
            metrics = self.model.train_step(batch)
            self.state.global_step += 1
            
            loss = metrics.get('loss', 0.0)
            total_loss += loss
            steps += 1
            
            # Log step-level metrics
            self.writer.add_scalar('Train/Loss', loss, self.state.global_step)
            
            # Update progress bar
            pbar.set_postfix(loss=f"{loss:.4f}")
            
            if self.debug_mode and i >= 0: # Break after 1st batch (index 0)
                logger.info("DEBUG: Breaking train loop")
                break
                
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
                
        avg_loss = total_loss / max(1, steps)
        
        results = {'val_loss': avg_loss}
        
        if total_wer > 0 or total_cer > 0:
            results['val_wer'] = total_wer / max(1, steps)
            results['val_cer'] = total_cer / max(1, steps)
            results['val_bleu'] = total_bleu / max(1, steps)
        
        return results
