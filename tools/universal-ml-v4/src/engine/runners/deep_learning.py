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
        self.debug_done = False # One-time debug logs
        
        # Seq2Seq Token IDs (synced from scripts/train.py)
        # Using .get() for dict access (getattr fails on dict keys)
        data_conf = config.get("data", {})
        self.pad_token_id = data_conf.get("pad_token_id", 0)
        self.bos_token_id = data_conf.get("bos_token_id", 0)
        self.eos_token_id = data_conf.get("eos_token_id", 0)
        self.tokenizer = None # Injected by train.py
        
        logger.info(f"[DeepLearningRunner] Final Sync: PAD={self.pad_token_id}, BOS={self.bos_token_id}, EOS={self.eos_token_id}")
        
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

    def run(self, train_loader, val_loader=None, id_to_gloss=None, max_batches: int = None, tokenizer: Any = None):
        """
        Execute the full training job.
        """
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.max_batches = max_batches
        self.id_to_gloss = id_to_gloss
        self.tokenizer = tokenizer
        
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
        # Save a special checkpoint on failure/interrupt if enabled
        checkpoint_conf = self.config.get("checkpointing", {})
        if isinstance(checkpoint_conf, dict):
            enabled = checkpoint_conf.get("enabled", True)
        else:
            enabled = getattr(checkpoint_conf, "enabled", True)
            
        if not enabled:
            logger.info("Checkpointing disabled in config. Skipping emergency interrupt save.")
            return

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
        
        for batch_idx, batch in enumerate(pbar):
            t_data_ready = time.perf_counter()
            data_wait = t_data_ready - t_batch_end
            
            # Track physical batch size
            phys_bs = batch["keypoints"].shape[0]
            seq_len = batch["keypoints"].shape[1]
            batch_sizes.append((phys_bs, seq_len))
            
            # Forward + backward (no optimizer step)
            # Scale loss so gradients are averaged over the logical batch
            scale = phys_bs / self.logical_batch_size if self.use_grad_accum else 1.0
            
            # One-time Train qualitative log (Batch 0, Epoch 0)
            if epoch == 0 and batch_idx == 0 and not getattr(self, "_train_qual_logged", False) and self.tokenizer:
                loss_val, preds, shifted_targets = self._forward_backward(batch, scale, return_preds=True)
                
                log_preds_count = self.config.get("logging", {}).get("log_preds_count", 5)
                logger.info("--- [Training Diagnostics: Qualitative (Live Generator)] ---")
                for b_idx in range(min(preds.size(0), log_preds_count)):
                    meta = batch["metadata"][b_idx] if "metadata" in batch else {}
                    source_info = meta.get("semantic_glosses") or meta.get("glosses") or meta.get("video_id") or "(no info)"
                    source_text = " ".join(source_info) if isinstance(source_info, list) else str(source_info)
                    
                    # Teacher Forcing predictions (argmax of logits)
                    p_ids = torch.argmax(preds[b_idx], dim=-1).tolist()
                    # [v021] Failsafe: Filter out PAD to avoid "ectable" string noise
                    p_ids = [pid for pid in p_ids if pid != self.pad_token_id]
                    
                    ref_ids = shifted_targets[b_idx].tolist()
                    ref_ids = [rid for rid in ref_ids if rid != self.pad_token_id]
                    
                    ref_text = batch["text"][b_idx] if "text" in batch else self.tokenizer.decode(ref_ids, skip_special_tokens=True)
                    pred_text = self.tokenizer.decode(p_ids, skip_special_tokens=True)
                    
                    logger.info(f"Sample {b_idx}: [GLOSS: {source_text}] -> [REF: {ref_text}]")
                    if b_idx == 0:
                        logger.info(f"   (Initial Model Predictions): {pred_text[:80]}...")
                logger.info("----------------------------------------------------------")
                self._train_qual_logged = True
            else:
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
        
        # [Stability Orbit] Qualitative Diagnostics Setup
        log_conf = self.config.get("logging", {})
        log_preds_count = log_conf.get("log_predictions", 0) if isinstance(log_conf, dict) else getattr(log_conf, "log_predictions", 0)
        
        data_conf = self.config.get("data", {})
        task_mode = data_conf.get("task_mode", "classification") if isinstance(data_conf, dict) else getattr(data_conf, "task_mode", "classification")
        
        qual_diagnostics = []
        
        with torch.no_grad():
            pbar = tqdm(self.val_loader, desc=f"Epoch {self.current_epoch} [Val]")
            for batch in pbar:
                loss_val, preds, seq_targets = self._eval_batch(batch, return_preds=True)
                total_loss += loss_val
                pbar.set_postfix({"loss": f"{loss_val:.4f}"})
                
                # Gather Qualitative Info
                if len(qual_diagnostics) < log_preds_count and task_mode == "seq2seq" and hasattr(self, "id_to_gloss"):
                    # preds is (B, T_pred) indices from greedy decoding
                    # seq_targets is (B, T_ref) tokens from dataset
                    for b_idx in range(min(preds.size(0), log_preds_count - len(qual_diagnostics))):
                        # Use tokenizer to decode properly
                        p_line = preds[b_idx].tolist()
                        t_line = seq_targets[b_idx].tolist()
                        
                        # [v021] Filter out PAD tokens manually to ensure clean decoding (skip_special_tokens failsafe)
                        p_line = [pid for pid in p_line if pid != self.pad_token_id]
                        t_line = [tid for tid in t_line if tid != self.pad_token_id]
                        
                        # Extract source (semantic_glosses -> surface glosses -> video_id)
                        meta = batch["metadata"][b_idx] if "metadata" in batch else {}
                        source_info = meta.get("semantic_glosses") or meta.get("glosses") or meta.get("video_id") or "(no info)"
                        
                        # Find first EOS (starting from index 1 to avoid BOS collision)
                        try:
                            eos_pos = p_line[1:].index(self.eos_token_id) + 1
                        except ValueError:
                            eos_pos = -1
                            
                        diag = {
                            "source": source_info,
                            "ref": self.tokenizer.decode(t_line, skip_special_tokens=True),
                            "pred": self.tokenizer.decode(p_line, skip_special_tokens=True),
                            "p_ids": p_line,
                            "eos_pos": eos_pos
                        }
                        qual_diagnostics.append(diag)
                
                # [v027] One-time per epoch: Conditioning Diagnostic: Generation Ablation
                if not getattr(self, f"_diag_logged_e{self.current_epoch}", False):
                    # Use the first sample and run 3 variants of generation
                    try:
                        # Get a fresh batch for clean comparison
                        test_batch = next(iter(self.val_loader)) 
                        kp_test = test_batch["keypoints"][:1].to(self.device)
                        mem_mask_test = ~(test_batch["kp_mask"][:1].to(self.device))
                        ref_text = test_batch.get("text", ["N/A"])[0]
                        
                        def decode_gen(x):
                            p_ids = self.model.generate(
                                x, max_length=20, 
                                bos_index=self.bos_token_id, 
                                eos_index=self.eos_token_id, 
                                pad_index=self.pad_token_id,
                                memory_padding_mask=mem_mask_test
                            )
                            return self.tokenizer.decode(p_ids[0].tolist(), skip_special_tokens=True)

                        logger.info(f"--- [Conditioning Diagnostic: Generation Ablation (Epoch {self.current_epoch})] ---")
                        logger.info(f"  Reference Sentence: {ref_text}")
                        logger.info(f"  A) Normal Input:   {decode_gen(kp_test)}")
                        
                        # [v040] FIX: Actually shuffle the temporal dimension (T) of the first batch sample.
                        # kp_test is (1, T, D). We want (1, randperm(T), D).
                        T = kp_test.size(1)
                        if T > 1:
                            shuffled_idx = torch.randperm(T)
                            kp_shuffled = kp_test[:, shuffled_idx, :]
                            logger.info(f"  B) Shuffled Input: {decode_gen(kp_shuffled)}")
                        else:
                            logger.info(f"  B) Shuffled Input: (Sequence too short to shuffle)")
                            
                        logger.info(f"  C) Zeroed Input:   {decode_gen(kp_test * 0)}")
                        logger.info("------------------------------------------------------")
                        setattr(self, f"_diag_logged_e{self.current_epoch}", True)
                    except Exception as e:
                        logger.warning(f"Could not run Generation Ablation: {e}")

                # One-time Train qualitative log during first epoch
                if self.current_epoch == 0 and not getattr(self, "_train_qual_logged", False) and len(qual_diagnostics) >= log_preds_count:
                    logger.info("--- [Training Diagnostics: Qualitative (Batch 0)] ---")
                    for i, d in enumerate(qual_diagnostics[:log_preds_count]):
                         source_info = d['source']
                         source_text = " ".join(source_info) if isinstance(source_info, list) else str(source_info)
                         logger.info(f"Sample {i}: [SOURCE: {source_text}] -> [REF: {d['ref']}]")
                    logger.info("-----------------------------------------------------")
                    self._train_qual_logged = True
                
        if len(self.val_loader) == 0:
            logger.warning("Validation loader is empty. Skipping metrics calculation.")
            return {}
            
        avg_loss = total_loss / len(self.val_loader)
        metrics = self.metric_manager.compute()
        
        if log_preds_count > 0 and task_mode == "seq2seq" and self.tokenizer:
            logger.info("--- [Validation Diagnostics: Qualitative] ---")
            for i, d in enumerate(qual_diagnostics[:log_preds_count]):
                 logger.info(f"Sample {i}:")
                 source_info = d['source']
                 source_text = " ".join(source_info) if isinstance(source_info, list) else str(source_info)
                 logger.info(f"  Source Info: {source_text}")
                 logger.info(f"  Reference text: {d['ref']}")
                 logger.info(f"  Predicted text: {d['pred']}")
                 logger.info(f"  First 15 IDs:   {d['p_ids'][:15]}")
                 logger.info(f"  First EOS Pos:  {d['eos_pos']}")
            logger.info("---------------------------------------------")

        return {"val_loss": avg_loss, **{f"val_{k}": v for k, v in metrics.items()}}

    def _forward_backward(self, batch: Dict[str, torch.Tensor], loss_scale: float = 1.0, return_preds: bool = False) -> Union[float, Tuple[float, torch.Tensor, torch.Tensor]]:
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
                # Note: token_mask is True for valid tokens, False for pad.
                raw_token_mask = batch["token_mask"].to(self.device, non_blocking=True)
                tgt_padding_mask = ~(raw_token_mask)[:, :-1]
                
                # Decoder-input (starts with BOS) vs Shifted-target (ends with EOS)
                dec_input = seq_targets[:, :-1]
                shifted_targets = seq_targets[:, 1:]
                shifted_mask = raw_token_mask[:, 1:]
                
                # [v029] Decoder Word Dropout (Step 4)
                # Randomly zero out input tokens during training to prevent LM overfitting and force conditioning
                train_conf = self.config.get("training", {})
                dropout_p = train_conf.get("decoder_input_dropout", 0.0)
                
                # --- [v032] Clean Test Verification ---
                if not self.debug_done and self.current_epoch == 0:
                    if dropout_p > 0:
                        logger.info(f"[v032] Decoder Word Dropout: ENABLED (p={dropout_p})")
                    else:
                        logger.info(f"[v032] Decoder Word Dropout: DISABLED (Clean Test)")

                if self.model.training and dropout_p > 0:
                    # Create mask: True for tokens to keep, False for tokens to drop
                    word_mask = (torch.rand(dec_input.shape, device=self.device) > dropout_p)
                    # We always keep the BOS token (index 0) to ensure the sequence can start
                    word_mask[:, 0] = True
                    # Replace dropped tokens with UNK or 0 (PAD)
                    dec_input = dec_input.where(word_mask, torch.tensor(self.pad_token_id, device=self.device))
                
                # --- [Stability Orbit] Debug Logs (One-time) ---
                if not self.debug_done and self.current_epoch == 0:
                    self.debug_done = True
                    b_idx = 0
                    logger.info(f"[Debug] Shift-Alignment (Batch {b_idx})")
                    logger.info(f"  Decoder Input (starts with BOS): {dec_input[b_idx, :10].tolist()}")
                    logger.info(f"  Shifted Target (ends with EOS): {shifted_targets[b_idx, :10].tolist()}")
                    
                    bos_count = (dec_input == self.bos_token_id).sum().item()
                    eos_count_pre = (shifted_targets == self.eos_token_id).sum().item()
                    eos_count_post = ((shifted_targets == self.eos_token_id) & shifted_mask).sum().item()
                    
                    logger.info(f"  BOS in Input: {bos_count} | EOS in Target (Pre-Mask): {eos_count_pre} | EOS (Post-Mask): {eos_count_post}")
                    
                    # [v027] Loss Ablation Diagnostic
                    # Determine if the decoder is conditioning on the encoder
                    with torch.no_grad():
                        # Normal forward pass
                        preds_normal = self.model(kp, tgt_tokens=dec_input, tgt_padding_mask=tgt_padding_mask, memory_padding_mask=memory_padding_mask)
                        loss_normal = torch.nn.functional.cross_entropy(preds_normal.transpose(1, 2), shifted_targets, ignore_index=self.pad_token_id)
                        
                        # Zeroed forward pass
                        preds_zeroed = self.model(kp * 0, tgt_tokens=dec_input, tgt_padding_mask=tgt_padding_mask, memory_padding_mask=memory_padding_mask)
                        loss_zeroed = torch.nn.functional.cross_entropy(preds_zeroed.transpose(1, 2), shifted_targets, ignore_index=self.pad_token_id)
                        
                        inc = (loss_zeroed - loss_normal) / (loss_normal + 1e-6) * 100
                        logger.info(f"--- [Conditioning Diagnostic: Loss Ablation] ---")
                        logger.info(f"  Normal Loss: {loss_normal.item():.4f}")
                        logger.info(f"  Zeroed Loss: {loss_zeroed.item():.4f} ({inc:+.2f}% change)")

                        # [v029] Deep-Internal Diagnostics (Step 1 & 2)
                        mask_pct = (memory_padding_mask.float().mean() * 100).item()
                        mem_std = kp.std().item()
                        mem_max = kp.max().item()
                        
                        norms = {"self_attn": 0.0, "cross_attn": 0.0, "ffn": 0.0}
                        found_decoder = False
                        target_model = getattr(self.model, "model", self.model)
                        for layer in getattr(target_model, "layers", []):
                            if hasattr(layer, "get_internal_norms"):
                                norms = layer.get_internal_norms()
                                found_decoder = True
                                break
                        
                        logger.info(f"--- [Conditioning Diagnostic: Internal Signal Analysis] ---")
                        logger.info(f"  Encoder Memory: std={mem_std:.4f}, max={mem_max:.4f}, masked={mask_pct:.1f}%")
                        if found_decoder:
                            ratio = norms["cross_attn"] / (norms["self_attn"] + 1e-6)
                            logger.info(f"  Internal Energy: Self-Attn={norms['self_attn']:.4f}, Cross-Attn={norms['cross_attn']:.4f} (Ratio: {ratio:.4f})")
                            if ratio < 0.01:
                                logger.error("🚨 CRITICAL: Cross-Attention signal is 100x weaker than Self-Attention!")
                        else:
                            logger.warning("  (Could not find DiagnosticTransformerDecoderLayer to retrieve norms)")

                        if abs(inc) < 1.0:
                             logger.warning("🚨 CONDITIONING COLLAPSE: Decoder ignores encoder (Loss barely changes with zeroed input)!")
                        else:
                             logger.info("✅ Encoder contribution detected (Loss increases with zeroed input).")

                    if eos_count_pre > 0 and eos_count_post == 0:
                         logger.error("🛑 BUG DETECTED: EOS tokens are being masked out by mistake!")
                # -----------------------------------------------

                preds = self.model(
                     kp, 
                     tgt_tokens=dec_input, 
                     tgt_padding_mask=tgt_padding_mask,
                     memory_padding_mask=memory_padding_mask
                ) 
                
                # CrossEntropyLoss expects (B, C, ...). Preds is (B, T, V)
                preds_loss = preds.transpose(1, 2)
                
                # [Stability Orbit] Robust Masking
                # If PAD == EOS, value-based ignore_index will hide the EOS target.
                if self.pad_token_id == self.eos_token_id:
                    # 'none' to get per-token loss
                    raw_token_loss = torch.nn.functional.cross_entropy(
                        preds_loss, shifted_targets, 
                        reduction='none'
                    )
                    # Apply explicit mask (shifted_mask is True for tokens to keep)
                    masked_loss = raw_token_loss * shifted_mask.float()
                    loss = masked_loss.sum() / (shifted_mask.sum() + 1e-6)
                else:
                    # [v040] UNIFIED LOSS: Standardize on self.loss_fn to support label smoothing and ignore_index consistency.
                    # This fixes the mismatch between training and validation loss calculations.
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
            
        if return_preds:
            # For seq2seq, we want (loss, preds, shifted_targets)
            return (loss.item() / loss_scale if loss_scale != 1.0 else loss.item()), (preds if task_mode == "seq2seq" else preds), (shifted_targets if task_mode == "seq2seq" else targets)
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
                 greedy_preds = self.model.generate(
                     kp, 
                     max_length=seq_targets.size(1), 
                     bos_index=self.bos_token_id, 
                     eos_index=self.eos_token_id,
                     pad_index=self.pad_token_id,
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
            return loss.item(), (preds if task_mode == "seq2seq" else preds), (shifted_targets if task_mode == "seq2seq" else targets)
        return loss.item()
