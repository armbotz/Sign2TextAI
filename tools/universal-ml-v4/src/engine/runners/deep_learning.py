import torch
import torch.nn as nn
from typing import Dict, Any, Optional, List
import logging
from tqdm import tqdm
import os

from src.model.builder import ModelBuilder
from src.model.losses import LossFactory
from src.model.metrics import MetricManager
from src.engine.logger import UnifiedLogger
from src.engine.callbacks import CheckpointManager
from src.engine.scheduler import get_scheduler

logger = logging.getLogger(__name__)

class DeepLearningRunner:
    """
    The core execution loop.
    Manages Model, Optimizer, DataLoaders, and Logging.
    """
    def __init__(self, config: Dict[str, Any], device: str = 'cuda'):
        self.config = config
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        
        # 1. Setup components
        self._setup_components()
        
        # 2. Setup Logging & Checkpointing
        self.run_dir = config.get("run_dir", "experiments/default")
        self.logger = UnifiedLogger(self.run_dir, config.get("logging", {}))
        self.checkpoint_manager = CheckpointManager(self.run_dir, config.get("checkpointing", {}))
        
        # 3. Training state
        self.current_epoch = 0
        self.global_step = 0
        
        # AMP
        self.use_amp = config.get("training", {}).get("use_amp", False)
        self.scaler = torch.amp.GradScaler('cuda') if self.use_amp and self.device.type == 'cuda' else None

    def load_checkpoint(self, checkpoint_path: str):
        """
        Load weights, optimizer state, and training progress from a .ckpt file.
        """
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        logger.info(f"Loading checkpoint from {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        # Load weights
        self.model.load_state_dict(checkpoint['state_dict'])
        
        # Load optimizer state
        if 'optimizer_state_dict' in checkpoint:
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        # Restore progress
        self.current_epoch = checkpoint.get('epoch', 0) + 1  # Start from next epoch
        self.global_step = checkpoint.get('step', 0)
        
        logger.info(f"Resuming from epoch {self.current_epoch}, step {self.global_step}")

    def _setup_components(self):
        """
        Instantiate Model, Optimizer, Scheduler, and Loaders from Config.
        """
        model_conf = self.config["model"]
        data_conf = self.config["data"]
        train_conf = self.config["training"]
        
        # Model
        builder = ModelBuilder()
        input_shape = tuple(data_conf.get("input_shape", (1, 30, 86, 3)))
        self.model = builder.build_model(model_conf, input_shape).to(self.device)
        
        # Log parameter count
        total_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        logger.info(f"Model built with {total_params:,} trainable parameters")
        
        # Loss
        self.loss_fn = LossFactory.create(train_conf.get("loss", "CrossEntropy"))
        
        # Metrics
        self.metric_manager = MetricManager(train_conf.get("metrics", [{"type": "Accuracy"}]))
        
        # Optimizer
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), 
            lr=train_conf.get("lr", 1e-3),
            weight_decay=train_conf.get("weight_decay", 0.0)
        )
        
        # Scheduler will be initialized in run() after loader is available
        self.scheduler = None
        
        self.train_loader = None
        self.val_loader = None

    def run(self, train_loader, val_loader=None):
        """
        Execute the full training job.
        """
        self.train_loader = train_loader
        self.val_loader = val_loader
        
        if self.train_loader is None:
            logger.error("No train_loader provided to Runner.run()")
            return

        epochs = self.config["training"].get("epochs", 10)
        
        # 4. Late-bind Scheduler (optional per-batch stepping)
        # We can now calculate total_steps because we have the loader
        steps_per_epoch = len(self.train_loader)
        total_steps = epochs * steps_per_epoch
        
        train_conf = self.config["training"]
        scheduler_result = get_scheduler(
            self.optimizer, 
            train_conf.get("scheduler", {}), 
            total_steps=total_steps
        )
        self.scheduler, self.scheduler_steps_on_epoch = scheduler_result
        logger.info(f"Scheduler initialized: {type(self.scheduler).__name__} "
                    f"({'epoch-level' if self.scheduler_steps_on_epoch else f'{total_steps} total steps'})")
        
        try:
            for epoch in range(self.current_epoch, epochs):
                self.current_epoch = epoch
                
                # Train
                train_metrics = self.train_epoch(epoch)
                
                # Validate
                val_metrics = {}
                if self.val_loader:
                    val_metrics = self.validate()
                
                # Log VRAM usage
                if self.device.type == 'cuda':
                    peak_mb = torch.cuda.max_memory_allocated(self.device) / 1024**2
                    logger.info(f"Peak VRAM: {peak_mb:.0f} MB")
                    torch.cuda.reset_peak_memory_stats(self.device)
                
                # Combine metrics
                all_metrics = {**train_metrics, **val_metrics}
                
                # Step epoch-level scheduler (plateau) with val_loss
                if self.scheduler and self.scheduler_steps_on_epoch:
                    val_loss = val_metrics.get("val_loss", train_metrics.get("train_loss", 0))
                    self.scheduler.step(val_loss)
                
                # Log current LR
                if self.optimizer.param_groups:
                    current_lr = self.optimizer.param_groups[0]['lr']
                    all_metrics['lr'] = current_lr
                
                # Log
                self.logger.log_metrics(all_metrics, epoch)
                
                # Checkpoint
                self.checkpoint_manager.save(
                    self.model, self.optimizer, all_metrics, epoch, self.global_step
                )
            
            # Mark as finished
            with open(os.path.join(self.run_dir, ".finished"), "w") as f:
                f.write("done")

        except KeyboardInterrupt:
            logger.warning("Training interrupted by user. Saving emergency checkpoint.")
            self._save_interrupted()
            raise KeyboardInterrupt
        except Exception as e:
            logger.error(f"Training crashed: {e}")
            self._save_interrupted()
            raise e

    def _save_interrupted(self):
        # Save a special checkpoint on failure/interrupt
        state = {
            "epoch": self.current_epoch,
            "step": self.global_step,
            "state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
        }
        path = os.path.join(self.run_dir, "checkpoints", "interrupted.ckpt")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(state, path)
        logger.info(f"Interrupted checkpoint saved to {path}")

    def train_epoch(self, epoch: int) -> Dict[str, float]:
        self.model.train()
        self.metric_manager.reset()
        total_loss = 0
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch} [Train]")
        for batch in pbar:
            loss_val = self._run_batch(batch, is_train=True)
            total_loss += loss_val
            
            pbar.set_postfix({"loss": f"{loss_val:.4f}"})
            self.global_step += 1
            
            # Step per-batch scheduler (cosine, multistep) — NOT plateau
            if self.scheduler and not self.scheduler_steps_on_epoch:
                self.scheduler.step()
            
        avg_loss = total_loss / len(self.train_loader)
        metrics = self.metric_manager.compute()
        return {"train_loss": avg_loss, **{f"train_{k}": v for k, v in metrics.items()}}

    def validate(self) -> Dict[str, float]:
        self.model.eval()
        self.metric_manager.reset()
        total_loss = 0
        
        pbar = tqdm(self.val_loader, desc=f"Epoch {self.current_epoch} [Val]")
        with torch.no_grad():
            for batch in pbar:
                loss_val = self._run_batch(batch, is_train=False)
                total_loss += loss_val
                pbar.set_postfix({"loss": f"{loss_val:.4f}"})
                
        avg_loss = total_loss / len(self.val_loader)
        metrics = self.metric_manager.compute()
        return {"val_loss": avg_loss, **{f"val_{k}": v for k, v in metrics.items()}}

    def _run_batch(self, batch: Dict[str, torch.Tensor], is_train: bool) -> float:
        kp = batch["keypoints"].to(self.device)
        targets = batch["class_id"].to(self.device)
        
        device_type = self.device.type
        amp_enabled = self.use_amp and device_type == 'cuda'
        
        if is_train:
            self.optimizer.zero_grad()
            
            with torch.amp.autocast(device_type=device_type, enabled=amp_enabled):
                preds = self.model(kp)
                if preds.dim() == 4:
                    preds = torch.mean(preds, dim=[1, 2])
                elif preds.dim() == 3:
                    preds = torch.mean(preds, dim=1)
                
                loss = self.loss_fn(preds, targets)
            
            if amp_enabled:
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                self.optimizer.step()
                
            self.metric_manager.update(preds, targets)
            return loss.item()
        else:
            preds = self.model(kp)
            if preds.dim() == 4:
                preds = torch.mean(preds, dim=[1, 2])
            elif preds.dim() == 3:
                preds = torch.mean(preds, dim=1)
                
            loss = self.loss_fn(preds, targets)
            self.metric_manager.update(preds, targets)
            return loss.item()
