import torch
import torch.nn as nn
from typing import Dict, Any, Optional, List, Union, Tuple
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
            
            # CRITICAL FIX: The loaded state_dict overwrites the current learning rates
            # with the ones saved at the time of checkpointing (e.g. 0.001 from the peak).
            # We must explicitly force the optimizer back to the YAML config's base_lr.
            base_lr = self.config.get("training", {}).get("lr", 1e-3)
            for param_group in self.optimizer.param_groups:
                if param_group.get("name") == "body" and getattr(self, "freeze_epochs", 0) > self.current_epoch and getattr(self, "frozen_lr", None):
                    param_group['lr'] = self.frozen_lr
                    param_group['initial_lr'] = self.frozen_lr
                else:
                    param_group['lr'] = base_lr
                    param_group['initial_lr'] = base_lr
            logger.info(f"Forced restored optimizer learning rates to config base_lr: {base_lr}")
        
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
        
        # torch.compile for kernel fusion (Triton backend — Linux only)
        import platform
        if self.device.type == 'cuda' and platform.system() != 'Windows':
            try:
                self.model = torch.compile(self.model)
                logger.info("Model compiled with torch.compile (inductor backend)")
            except Exception as e:
                logger.warning(f"torch.compile failed, falling back to eager mode: {e}")
        elif self.device.type == 'cuda':
            logger.info("torch.compile skipped (Triton not available on Windows)")
        
        # Loss
        self.loss_fn = LossFactory.create(train_conf.get("loss", "CrossEntropy"))
        
        # Metrics
        self.metric_manager = MetricManager(train_conf.get("metrics", [{"type": "Accuracy"}]))
        
        # Batch size resolution (backward-compatible)
        legacy_bs = train_conf.get("batch_size", 32)
        self.logical_batch_size = train_conf.get("logical_batch_size", None) or legacy_bs
        
        # USE_GRAD_ACCUM IS ALWAYS TRUE IF TARGET > 1
        # This keeps optimizer steps consistent even when BucketSampler yields small batches.
        self.use_grad_accum = self.logical_batch_size > 1
        self.physical_batch_size = train_conf.get("physical_batch_size", None) or legacy_bs
        self.gradient_clip_val = train_conf.get("gradient_clip_val", 0.0)
        
        if self.use_grad_accum:
            logger.info(f"Gradient accumulation enabled: "
                       f"logical_bs={self.logical_batch_size}, physical_bs={self.physical_batch_size}")
        else:
            logger.info(f"Batch size: {self.logical_batch_size} (no gradient accumulation)")
        if self.gradient_clip_val > 0:
            logger.info(f"Gradient clipping enabled: max_norm={self.gradient_clip_val}")
        
        # Optimizer (fused=True for single-kernel parameter updates on CUDA)
        use_fused = self.device.type == 'cuda'
        
        self.freeze_epochs = train_conf.get("freeze_epochs", 0)
        self.frozen_lr = train_conf.get("frozen_lr", None)
        base_lr = train_conf.get("lr", 1e-3)
        weight_decay = train_conf.get("weight_decay", 0.0)
        
        if self.freeze_epochs > 0 and hasattr(self.model, "layers") and len(self.model.layers) > 0:
            head_idx = str(len(self.model.layers) - 1)
            body_params = []
            head_params = []
            for name, param in self.model.named_parameters():
                if name.startswith(f"layers.{head_idx}"):
                    head_params.append(param)
                else:
                    body_params.append(param)
            
            opt_class = torch.optim.AdamW if train_conf.get("optimizer", "adam").lower() == "adamw" else torch.optim.Adam
            
            self.optimizer = opt_class([
                {"params": body_params, "lr": base_lr, "name": "body"},
                {"params": head_params, "lr": base_lr, "name": "head"}
            ], weight_decay=weight_decay, fused=use_fused)
            logger.info(f"Staged finetuning enabled ({self.freeze_epochs} epochs frozen)")
        else:
            opt_class = torch.optim.AdamW if train_conf.get("optimizer", "adam").lower() == "adamw" else torch.optim.Adam
            self.optimizer = opt_class(
                self.model.parameters(), 
                lr=base_lr,
                weight_decay=weight_decay,
                fused=use_fused
            )
        if use_fused:
            logger.info(f"Using fused {opt_class.__name__} optimizer")
        else:
            logger.info(f"Using {opt_class.__name__} optimizer")
        
        # Scheduler will be initialized in run() after loader is available
        self.scheduler = None
        
        self.train_loader = None
        self.val_loader = None
        
        # Preprocessors and augmentations (set externally via setup_preprocessors)
        self.augmentations = torch.nn.ModuleList()
        self.feature_engineering_blocks = torch.nn.ModuleList()

    def setup_preprocessors(self, augmentations, feature_eng_blocks):
        """Move preprocessing modules to the model device for GPU-batched execution."""
        if augmentations:
            self.augmentations = torch.nn.ModuleList(augmentations).to(self.device)
            logger.info(f"GPU augmentations loaded: {[type(a).__name__ for a in self.augmentations]}")
        if feature_eng_blocks:
            self.feature_engineering_blocks = torch.nn.ModuleList(feature_eng_blocks).to(self.device)
            logger.info(f"GPU feature engineering loaded: {[type(b).__name__ for b in self.feature_engineering_blocks]}")

    def run(self, train_loader, val_loader=None, id_to_gloss=None, max_batches: int = None):
        """
        Execute the full training job.
        """
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.max_batches = max_batches
        self.id_to_gloss = id_to_gloss
        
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
            total_steps=total_steps,
            steps_per_epoch=steps_per_epoch
        )
        self.scheduler, self.scheduler_steps_on_epoch = scheduler_result
        logger.info(f"Scheduler initialized: {type(self.scheduler).__name__} "
                    f"({'epoch-level' if self.scheduler_steps_on_epoch else f'{total_steps} total steps'})")
        
        try:
            for epoch in range(self.current_epoch, epochs):
                self.current_epoch = epoch
                
                # Notify dataset/sampler of epoch change (essential for Infinite Generative Samplers)
                has_set_epoch = False
                # Option A: Block-based system (RuntimeLoaderBlock)
                if hasattr(self.train_loader, "dataset") and hasattr(self.train_loader.dataset, "source_block"):
                    # Use the block-level set_epoch if available
                    source = self.train_loader.dataset.source_block
                    if hasattr(source, "set_epoch"):
                        source.set_epoch(epoch)
                        has_set_epoch = True
                
                # Option B: Batch Sampler (BucketSampler needs synchronization too)
                if hasattr(self.train_loader, "batch_sampler") and hasattr(self.train_loader.batch_sampler, "set_epoch"):
                    self.train_loader.batch_sampler.set_epoch(epoch)
                    has_set_epoch = True
                    
                if has_set_epoch:
                    # CRITICAL: Cleanup before the heavy ProcessPoolExecutor (on Windows)
                    import gc
                    gc.collect()
                    torch.cuda.empty_cache()
                    
                # Train
                self.model.train()
                train_metrics = self.train_epoch(epoch, max_batches=self.max_batches)
                
                # Diagnostic: Capture Peak Train VRAM
                if self.device.type == 'cuda':
                    self.peak_train_mb = torch.cuda.max_memory_allocated(self.device) / 1024**2
                    logger.info(f"Epoch {epoch} [Train] Peak VRAM: {self.peak_train_mb:.0f} MB")
                    torch.cuda.reset_peak_memory_stats(self.device)
                
                # Cleanup after train (helps Windows memory release)
                import gc
                gc.collect()
                torch.cuda.empty_cache()
                
                # Validate
                val_metrics = {}
                if self.val_loader:
                    self.model.eval()
                    with torch.no_grad():
                        val_metrics = self.validate()
                    
                    # Cleanup after val
                    gc.collect()
                    torch.cuda.empty_cache()
                
                # Log VRAM usage (Split by phase)
                if self.device.type == 'cuda':
                    curr_mb = torch.cuda.memory_allocated(self.device) / 1024**2
                    peak_mb = torch.cuda.max_memory_allocated(self.device) / 1024**2
                    logger.info(f"Epoch {epoch} End | Current: {curr_mb:.0f} MB | Peak Epoch: {peak_mb:.0f} MB")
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

    def train_epoch(self, epoch: int, max_batches: int = None) -> Dict[str, float]:
        self.model.train()
        
        if getattr(self, "freeze_epochs", 0) > 0 and hasattr(self.model, "layers"):
            is_frozen = epoch < self.freeze_epochs
            head_idx = str(len(self.model.layers) - 1)
            for name, param in self.model.named_parameters():
                if not name.startswith(f"layers.{head_idx}"):
                    param.requires_grad = not is_frozen
            
            if is_frozen:
                logger.info(f"[Staged Finetuning] Body layers are FROZEN (epoch {epoch} < {self.freeze_epochs}). Training classification head only.")
            elif epoch == self.freeze_epochs:
                if getattr(self, "frozen_lr", None) is not None:
                    for param_group in self.optimizer.param_groups:
                        if param_group.get("name") == "body":
                            param_group["lr"] = self.frozen_lr
                    logger.info(f"[Staged Finetuning] Unfroze body layers, set body LR to {self.frozen_lr}.")
                else:
                    logger.info(f"[Staged Finetuning] Unfroze body layers.")
        
        self.metric_manager.reset()
        total_loss = 0
        
        # Timing diagnostics
        import time
        total_data_wait = 0.0
        total_compute = 0.0
        batch_count = 0
        batch_sizes = []
        logical_steps = 0
        
        from multiprocessing import current_process
        proc_name = current_process().name
        
        num_batches = len(self.train_loader)
        
        # PRE-WORKER HYGIENE: Trigger GC now to minimize the size of the 
        # main process memory that is "inherited" by spawned children.
        import gc
        gc.collect()
        torch.cuda.empty_cache()
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch} [Train]")
        t_batch_end = time.perf_counter()
        
        if proc_name == "MainProcess":
            # Only Main process handles memory fraction
            vram_alloc = torch.cuda.memory_allocated() / (1024**2)
            vram_res = torch.cuda.memory_reserved() / (1024**2)
            logger.info(f"Epoch {epoch} Start | VRAM: {vram_alloc:.0f}MB Allocated, {vram_res:.0f}MB Reserved")
        else:
            # Workers should be 100% CPU.
            worker_device = "cpu"
            if epoch == 0:
                logger.info(f"[{proc_name}] Sabotaging CUDA context to force CPU-only data loading.")
        
        if epoch == 0:
            logger.info(f"[BatchInfo] Total physical batches/epoch: {num_batches} | "
                       f"Dataset size: {len(self.train_loader.dataset)} samples | "
                       f"logical_bs={self.logical_batch_size}, physical_bs={self.physical_batch_size}")
        
        # Gradient accumulation state
        accumulated_samples = 0
        self.optimizer.zero_grad()
        
        for batch in pbar:
            t_data_ready = time.perf_counter()
            data_wait = t_data_ready - t_batch_end
            
            # Track physical batch size
            phys_bs = batch["keypoints"].shape[0]
            seq_len = batch["keypoints"].shape[1]
            batch_sizes.append((phys_bs, seq_len))
            
            # Forward + backward (no optimizer step)
            # Scale loss so gradients are averaged over the logical batch
            scale = phys_bs / self.logical_batch_size if self.use_grad_accum else 1.0
            loss_val = self._forward_backward(batch, scale)
            accumulated_samples += phys_bs
            
            # Optimizer step when logical batch is full or last batch
            batch_count += 1
            is_last = (batch_count == num_batches)
            if accumulated_samples >= self.logical_batch_size or is_last:
                # Unscale before clipping when using AMP
                if self.use_amp:
                    self.scaler.unscale_(self.optimizer)
                
                # Gradient clipping (after unscale, before step)
                if self.gradient_clip_val > 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.gradient_clip_val
                    )
                
                if self.use_amp:
                    scale_before = self.scaler.get_scale()
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    skip_lr_sched = (scale_before > self.scaler.get_scale())
                else:
                    self.optimizer.step()
                    skip_lr_sched = False
                    
                self.optimizer.zero_grad()
                accumulated_samples = 0
                logical_steps += 1
                
                # Step scheduler only on logical steps (when optimizer actually steps)
                if self.scheduler and not self.scheduler_steps_on_epoch and not skip_lr_sched:
                    self.scheduler.step()
            
            t_compute_done = time.perf_counter()
            compute_time = t_compute_done - t_data_ready
            
            total_data_wait += data_wait
            total_compute += compute_time
            total_loss += loss_val
            
            pbar.set_postfix({
                "loss": f"{loss_val:.4f}", 
                "bs": phys_bs, 
                "Accum": f"{accumulated_samples}/{self.logical_batch_size}"
            })
            self.global_step += 1
            
            # Early termination for debugging
            if max_batches and batch_count >= max_batches:
                logger.info(f"Reached max_batches ({max_batches}). Terminating epoch early.")
                break
            
            # # Log timing + batch size breakdown every 200 batches
            # if batch_count % 200 == 0:
            #     pct_wait = total_data_wait / (total_data_wait + total_compute) * 100
            #     recent = batch_sizes[-200:]
            #     bs_vals = [b[0] for b in recent]
            #     seq_vals = [b[1] for b in recent]
            #     logger.info(
            #         f"[Timing] Batches {batch_count-199}-{batch_count}: "
            #         f"DataWait={pct_wait:.0f}% | "
            #         f"PhysBatch={min(bs_vals)}-{max(bs_vals)} (avg {sum(bs_vals)/len(bs_vals):.0f}) | "
            #         f"SeqLen={min(seq_vals)}-{max(seq_vals)}"
            #     )
            
            t_batch_end = time.perf_counter()
            
        avg_loss = total_loss / batch_count
        raw_metrics = self.metric_manager.compute()
        
        # Seq2Seq Metric Post-processing for Training
        metrics = {}
        task_mode = self.config.get("data", {}).get("task_mode", "classification")
        for k, v in raw_metrics.items():
            if task_mode == "seq2seq" and k in ["TokenAccuracy", "ExactMatch", "BLEU", "chrF"]:
                if k in ["BLEU", "chrF"]:
                    # Generative metrics are N/A during teacher-forced training
                    continue 
                # Mark as Teacher-Forced to distinguish from real validation inference
                metrics[f"TF_{k}"] = v
            else:
                metrics[k] = v
        
        if epoch == 0:
            logger.info(f"[BatchInfo] Epoch completed: {batch_count} physical batches, {logical_steps} logical steps")
        
        # Diagnostic: Max Tokens seen in a single batch
        max_tokens_seen = max([bs * seq for bs, seq in batch_sizes]) if batch_sizes else 0
        logger.info(f"Epoch {epoch} [Train] Summary | Max Batch Tokens: {max_tokens_seen}")
        
        return {"train_loss": avg_loss, **{f"train_{k}": v for k, v in metrics.items()}}

    def validate(self) -> Dict[str, float]:
        self.model.eval()
        self.metric_manager.reset()
        total_loss = 0
        
        log_preds_count = self.config.get("logging", {}).get("log_predictions", 0)
        preds_logged = 0
        
        with torch.no_grad():
            pbar = tqdm(self.val_loader, desc=f"Epoch {self.current_epoch} [Val]")
            for batch in pbar:
                loss_val, preds, seq_targets = self._eval_batch(batch, return_preds=True)
                total_loss += loss_val
                pbar.set_postfix({"loss": f"{loss_val:.4f}"})
                
                # Diagnostic logging
                if preds_logged < log_preds_count and isinstance(self.loss_fn, torch.nn.CTCLoss) and getattr(self, "id_to_gloss", None):
                    b_idx = 0
                    blank_idx = self.config.get("training", {}).get("loss", {}).get("blank_index", 18244)
                    
                    if seq_targets is not None:
                        true_seq = [t.item() for t in seq_targets[b_idx] if t.item() != blank_idx]
                        true_words = [self.id_to_gloss.get(t, f"<{t}>") for t in true_seq]
                    else:
                        true_words = []
                        
                    pred_logits = preds.transpose(0, 1)[b_idx] # (T_out, C)
                    pred_indices = torch.argmax(pred_logits, dim=-1).cpu().numpy()
                    pred_words = [self.id_to_gloss.get(p, f"<{p}>") if p != blank_idx else "" for p in pred_indices]
                    
                    logger.info(f"[Diagnostic] True: {true_words}")
                    logger.info(f"[Diagnostic] Pred: {pred_words}")
                    preds_logged += 1
                
        if len(self.val_loader) == 0:
            logger.warning("Validation loader is empty. Skipping metrics calculation.")
            return {}
            
        avg_loss = total_loss / len(self.val_loader)
        metrics = self.metric_manager.compute()
        return {"val_loss": avg_loss, **{f"val_{k}": v for k, v in metrics.items()}}

    def _forward_backward(self, batch: Dict[str, torch.Tensor], loss_scale: float = 1.0) -> float:
        """Forward pass + scaled backward. Optimizer step is handled by train_epoch."""
        kp = batch["keypoints"].to(self.device, non_blocking=True)
        targets = batch["class_id"].to(self.device, non_blocking=True)
        
        # 1. Apply augmentations on GPU
        if self.augmentations:
            for aug in self.augmentations:
                kp = aug(kp)
                
        # 2. Extract advanced features on GPU from augmented coordinates
        if self.feature_engineering_blocks:
            for block in self.feature_engineering_blocks:
                kp = block(kp)
        
        device_type = self.device.type
        amp_enabled = self.use_amp and device_type == 'cuda'
        
        task_mode = self.config.get("data", {}).get("task_mode", "classification")
        
        with torch.amp.autocast(device_type=device_type, enabled=amp_enabled):
            if task_mode == "seq2seq":
                seq_targets = batch["tokens"].to(self.device, non_blocking=True)
                # True means active, False means padding. PyTorch expects True for ignored padding
                memory_padding_mask = ~(batch["kp_mask"].to(self.device, non_blocking=True))
                # Target mask needs to be shifted just like the targets!
                tgt_padding_mask = ~(batch["token_mask"].to(self.device, non_blocking=True))[:, :-1]
                
                # Model wrapper will handle the shifting internally or we can do it here. 
                # Let's pass the targets directly to the model.
                preds = self.model(
                     kp, 
                     tgt_tokens=seq_targets[:, :-1], 
                     tgt_padding_mask=tgt_padding_mask,
                     memory_padding_mask=memory_padding_mask
                ) 
                
                # CrossEntropyLoss expects (B, C, ...). Preds is (B, T, V)
                # We transpose to (B, V, T) for loss
                preds_loss = preds.transpose(1, 2)
                shifted_targets = seq_targets[:, 1:]
                
                loss = self.loss_fn(preds_loss, shifted_targets)
            else:
                # Classification/CTC
                preds = self.model(kp)
                
                if isinstance(self.loss_fn, nn.CTCLoss):
                    import torch.nn.functional as F
                    log_probs = F.log_softmax(preds, dim=-1).transpose(0, 1)
                    
                    seq_len = log_probs.shape[0]  # T_out
                    max_in_time = batch["keypoints"].shape[1]  # T_in
                    
                    input_lengths = batch["input_lengths"].to(self.device, non_blocking=True)
                    ratio = seq_len / float(max_in_time) if max_in_time > 0 else 1.0
                    reduced_lengths = torch.clamp((input_lengths.float() * ratio).long(), min=1, max=seq_len)
                    
                    target_lengths = batch["target_lengths"].to(self.device, non_blocking=True)
                    seq_targets = batch["tokens"].to(self.device, non_blocking=True)
                    
                    loss = self.loss_fn(log_probs, seq_targets, reduced_lengths, target_lengths)
                else:
                    if preds.dim() == 4:
                        preds = torch.mean(preds, dim=[1, 2])
                    elif preds.dim() == 3:
                        preds = torch.mean(preds, dim=1)
                    loss = self.loss_fn(preds, targets)
            
            # Scale loss for gradient accumulation (avg over logical batch)
            if loss_scale != 1.0:
                loss = loss * loss_scale
        
        if amp_enabled:
            self.scaler.scale(loss).backward()
        else:
            loss.backward()
        if task_mode == "seq2seq":
            # During training, we compute Teacher-Forced metrics (preds vs shifted_targets)
            # This is fast and provides a real-time signal of next-token prediction quality.
            self.metric_manager.update(preds, shifted_targets)
        elif targets.numel() > 0:
            self.metric_manager.update(preds, targets)
        elif isinstance(self.loss_fn, nn.CTCLoss):
            self.metric_manager.update(preds, seq_targets)
            
        return loss.item() / loss_scale if loss_scale != 1.0 else loss.item()

    def _eval_batch(self, batch: Dict[str, torch.Tensor], return_preds: bool = False) -> Union[float, Tuple[float, torch.Tensor, torch.Tensor]]:
        """Forward pass only for validation (no backward, no augmentations)."""
        kp = batch["keypoints"].to(self.device, non_blocking=True)
        targets = batch["class_id"].to(self.device, non_blocking=True)
        seq_targets = None
        
        # Apply deterministic feature extraction on GPU (NO augmentations here)
        if self.feature_engineering_blocks:
            for block in self.feature_engineering_blocks:
                kp = block(kp)
                
        task_mode = self.config.get("data", {}).get("task_mode", "classification")
        
        if task_mode == "seq2seq":
             seq_targets = batch["tokens"].to(self.device, non_blocking=True)
             
             memory_padding_mask = ~(batch["kp_mask"].to(self.device, non_blocking=True))
             tgt_padding_mask = ~(batch["token_mask"].to(self.device, non_blocking=True))[:, :-1]
             
             # During validation evaluation, we still use teacher forcing to compute the validation loss exactly like training loss.
             # Pure generative sequence-metric evaluation (BLEU/ROUGE) should be handled via a separate generation loop.
             preds = self.model(
                  kp, 
                  tgt_tokens=seq_targets[:, :-1], 
                  tgt_padding_mask=tgt_padding_mask,
                  memory_padding_mask=memory_padding_mask
             )
             
             preds_loss = preds.transpose(1, 2)
             shifted_targets = seq_targets[:, 1:]
             
             loss = self.loss_fn(preds_loss, shifted_targets)
             
             # Generative sequence-metric evaluation via Greedy Decoding
             if not getattr(self.model, "training", True) and len(self.metric_manager.metrics) > 0:
                 bos_index = seq_targets[0, 0].item() # The first token of target is always BOS
                 eos_index = self.config.get("data", {}).get("blank_index", 0)
                 
                 greedy_preds = self.model.generate(
                     kp, 
                     max_length=seq_targets.size(1), 
                     bos_index=bos_index, 
                     eos_index=eos_index,
                     memory_padding_mask=memory_padding_mask
                 )
                 # Both greedy_preds and seq_targets start with BOS token, they align directly.
                 self.metric_manager.update(greedy_preds, seq_targets)
                 
                 # Store predictions for qualitative logging if requested
                 preds = greedy_preds
        else:
            preds = self.model(kp)
            
            if isinstance(self.loss_fn, torch.nn.CTCLoss):
                import torch.nn.functional as F
                log_probs = F.log_softmax(preds, dim=-1).transpose(0, 1)
                
                seq_len = log_probs.shape[0]
                max_in_time = batch["keypoints"].shape[1]
                
                input_lengths = batch["input_lengths"].to(self.device, non_blocking=True)
                ratio = seq_len / float(max_in_time) if max_in_time > 0 else 1.0
                reduced_lengths = torch.clamp((input_lengths.float() * ratio).long(), min=1, max=seq_len)
                
                target_lengths = batch["target_lengths"].to(self.device, non_blocking=True)
                seq_targets = batch["tokens"].to(self.device, non_blocking=True)
                
                loss = self.loss_fn(log_probs, seq_targets, reduced_lengths, target_lengths)
            else:
                if preds.dim() == 4:
                    preds = torch.mean(preds, dim=[1, 2])
                elif preds.dim() == 3:
                    preds = torch.mean(preds, dim=1)
                    
                loss = self.loss_fn(preds, targets)
        if task_mode != "seq2seq":
            if targets.numel() > 0:
                self.metric_manager.update(preds, targets)
            elif isinstance(self.loss_fn, torch.nn.CTCLoss):
                self.metric_manager.update(preds, seq_targets)
            
        if return_preds:
            return loss.item(), preds, seq_targets
        return loss.item()
