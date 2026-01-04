import torch
import torch.optim as optim
from torch.utils.data import DataLoader, RandomSampler
from typing import Dict, Any, Optional
from tqdm import tqdm
import os
import collections

from src.engine.runners.base import AbstractRunner
from src.core.registry import Registry
from src.core.io_manager import IOManager
from src.core.system import set_high_priority, force_gc
from src.core.system import set_high_priority, force_gc
from src.data.io import ParquetDataset
from src.data.loader import PadCollate
from src.data.preprocessing import StandardScaler, IdentityTokenizer, TokenizerWrapper
from src.engine.task_adapter import TaskAdapter
from src.engine.logger import TensorboardLogger
from src.engine.checkpointer import Checkpointer
from src.evaluation.dispatcher import MetricDispatcher
from src.engine.callbacks import EarlyStopping, ModelSummary

class SimpleTrainer(AbstractRunner):
    """
    Increment 2 Robust Trainer.
    Includes: Validation, Checkpointing, Logging, Metrics, EarlyStopping.
    """
    def run(self):
        set_high_priority()
        
        # 1. Setup Infrastructure
        self.io = IOManager(
            experiment_name=self.config.get("experiment_name", "debug"),
            run_id=self.config.get("run_id", "default"),
            root_dir=self.output_dir
        )
        self.logger = TensorboardLogger(self.io.log_dir)
        self.checkpointer = Checkpointer(self.io.ckpt_dir)
        
        # 2. Setup Data
        print("Initializing Data...")
        
        # Tokenizer Logic
        tokenizer_path = self.config["data"].get("tokenizer_path")
        if tokenizer_path and os.path.exists(tokenizer_path):
            print(f"Loading tokenizer from {tokenizer_path}...")
            # Assuming TokenizerWrapper can load from json
            tokenizer = TokenizerWrapper()
            tokenizer.load(tokenizer_path)
        else:
            print("Using IdentityTokenizer (Default)...")
            tokenizer = IdentityTokenizer()

        train_ds = ParquetDataset(
            glob_pattern=self.config["data"]["train_pattern"],
            feature_columns=list(self.config["task"].get("input_mapping", {}).values()),
            target_column="sentence"
        )
        
        val_pattern = self.config["data"].get("val_pattern")
        val_ds = ParquetDataset(val_pattern, target_column="sentence") if val_pattern else train_ds

        collate_fn = PadCollate(dim=0)
        num_workers = self.config["data"].get("num_workers", 0)
        
        # Sampler Selection
        sampler_type = self.config["training"].get("sampler", "random")
        if sampler_type == "bucket":
            print("BucketSampler requested.")
            lengths = None
            # Check if dataset has 'length' column via PyArrow?
            # ParquetDataset doesn't expose table directly, but we can try to "peek" or add method.
            # But the dataset accepts glob pattern.
            # Let's add a helper to ParquetDataset to get lengths?
            # Or just iterate (slow).
            # For Incr 3, let's assume if it's ParquetDataset we can try to read 'length' column from first file or all.
            # Only support if dataset exposes `get_all_lengths()`.
            if hasattr(train_ds, "get_all_tuples"): # Custom method?
                 pass
            
            # Simple Hack: Iterate dataset if small, or add `get_lengths` to ParquetDataset
            # Modification: Add `get_column("length")` to ParquetDataset.
            try:
                if hasattr(train_ds, "get_column"):
                    print("Fetching lengths from dataset column 'length'...")
                    lengths = train_ds.get_column("length")
                    from src.data.loader import HybridBucketSampler
                    train_sampler = HybridBucketSampler(train_ds, batch_size=self.config["training"]["batch_size"], lengths=lengths, shuffle=True)
                    print(f"BucketSampler initialized with {len(lengths)} items.")
                else:
                    print("Dataset does not support get_column. Fallback to Random.")
                    train_sampler = RandomSampler(train_ds)
            except Exception as e:
                 print(f"BucketSampler init failed: {e}. Fallback to Random.")
                 train_sampler = RandomSampler(train_ds)
        else:
            train_sampler = RandomSampler(train_ds)

        train_loader = DataLoader(
             train_ds,
             batch_size=self.config["training"]["batch_size"],
             sampler=train_sampler,
             num_workers=num_workers,
             collate_fn=collate_fn,
             pin_memory=True,
             persistent_workers=(num_workers > 0)
        )
        
        val_loader = DataLoader(
             val_ds,
             batch_size=self.config["training"]["batch_size"], 
             shuffle=False,
             num_workers=num_workers,
             collate_fn=collate_fn,
             pin_memory=True,
             persistent_workers=(num_workers > 0)
        )
        
        
        # 3. Setup Task & Model
        print("Initializing Task and Model...")
        task = TaskAdapter(self.config["task"])
        
        # Update decoder vocabulary if using BPE (Moved logic here)
        if hasattr(tokenizer, "tokenizer"):
             # ... BPE Decode Logic ...
             def bpe_decode(model_output):
                 logits = model_output.get("out")
                 preds = torch.argmax(logits, dim=-1)
                 decoded = []
                 for i in range(preds.shape[0]):
                     ids = preds[i].tolist()
                     clean_ids = []
                     prev = -1
                     for idx in ids:
                         if idx != prev and idx != 0:
                             clean_ids.append(idx)
                         prev = idx
                     decoded.append(tokenizer.decode(clean_ids))
                 return decoded
             task.decode = bpe_decode

        if hasattr(task, "loss_fn"): task.loss_fn = task.loss_fn.to(self.device if hasattr(self, 'device') else torch.device('cpu')) # Device not set yet?
        self.task = task

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device
        if hasattr(self.task, "loss_fn"): self.task.loss_fn = self.task.loss_fn.to(device)

        # Builder / Dry Run Logic
        from src.modeling.builder import build_model
        dummy_input = None
        try:
             print("Fetching dummy batch for Dry Run...")
             first_batch = next(iter(train_loader))
             # Don't move to GPU for builder unless needed, but builder assumes CPU default or handle it?
             # My builder code casts dummy_input to CPU.
             # Need to use task to extract 'x'
             # Task requires dict on GPU usually?
             # Task.batch_to_model_inputs might just extract columns.
             # Let's try raw batch first.
             # But batch_to_model_inputs maps keys.
             
             # Mock to_gpu for cpu
             cpu_batch = {k: v for k,v in first_batch.items()}
             inputs = task.batch_to_model_inputs(cpu_batch) 
             dummy_input = inputs["x"]
             print(f"Dry Run Input Shape: {dummy_input.shape}")
        except Exception as e:
             print(f"Warning: Could not fetch batch for Dry Run ({e}). Dimensions must be explicit.")
        
        model = build_model(self.config["model"], dummy_input)
        self.model = model.to(device)
        
        optimizer = optim.AdamW(self.model.parameters(), lr=self.config["training"]["lr"])
        
        # Scheduler
        from src.engine.scheduler import LRScheduler
        scheduler_cfg = self.config["training"].get("scheduler", {})
        scheduler = LRScheduler(optimizer, scheduler_cfg) if scheduler_cfg else None
        
        # EMA
        ema_decay = self.config["training"].get("ema_decay", 0.0)
        ema_model = None
        if ema_decay > 0:
            from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
            print(f"EMA Enabled with decay {ema_decay}")
            # Ensure model on device before copying?
            ema_model = AveragedModel(self.model, multi_avg_fn=get_ema_multi_avg_fn(ema_decay), device=device)

        # AMP
        use_amp = self.config["training"].get("amp", False)
        # BF16 Check
        use_bf16 = False
        scaler = None
        if use_amp:
            if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
                use_bf16 = True
                print("AMP Enabled: Using BFloat16 (No Scaler)")
            else:
                from torch.cuda.amp import GradScaler
                scaler = GradScaler()
                print("AMP Enabled: Using Float16 (GradScaler)")
        
        # Utilities
        metrics_cfg = self.config.get("metrics", [])
        metric_dispatcher = MetricDispatcher(metrics_cfg)
        
        early_stopping = EarlyStopping(**self.config["training"].get("early_stopping", {}))
        
        ModelSummary().on_train_start(self)
        
        # 4. Loop
        epochs = self.config["training"]["max_epochs"]
        global_step = 0
        from torch.cuda.amp import autocast

        print(f"Starting training for {epochs} epochs...")
        
        try:
            for epoch in range(epochs):
                self.model.train()
                total_loss = 0
                steps = 0
                
                # EMA Update
                if ema_model:
                     # Update function can be called after optimizer step.
                     pass

                pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
                for batch in pbar:
                    # Tokenization (On-fly fallback if no BPE or if needed)
                    # If BPE is used, we might want to pre-tokenize?
                    # For Incr 3, let's keep on-fly but using BPE tokenizer if loaded.
                    if "token_ids" not in batch and "sentence" in batch:
                         raw_txt = batch["sentence"]
                         # Batch encode? TokenizerWrapper encode is single string.
                         # Need batch update in wrapper or loop.
                         token_ids = [torch.tensor(tokenizer.encode(t)) for t in raw_txt]
                         padded_ids = torch.nn.utils.rnn.pad_sequence(token_ids, batch_first=True, padding_value=0)
                         batch["token_ids"] = padded_ids

                    gpu_batch = self._to_gpu(batch)
                    
                    optimizer.zero_grad()
                    
                    # Forward with AMP
                    with autocast(dtype=torch.bfloat16 if use_bf16 else torch.float16, enabled=use_amp):
                        inputs = task.batch_to_model_inputs(gpu_batch)
                        outputs = self.model(inputs["x"])
                        loss_dict = task.compute_loss(outputs, gpu_batch)
                        loss = loss_dict["loss"]

                    # Backward
                    if scaler:
                        scaler.scale(loss).backward()
                        # Clip
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                        optimizer.step()
                    
                    if ema_model:
                        ema_model.update_parameters(self.model)

                    if scheduler: scheduler.step() # Step-wise or Epoch-wise? Configurable? Assume step for now.

                    # Logging
                    current_loss = loss.item()
                    total_loss += current_loss
                    steps += 1
                    global_step += 1
                    
                    if global_step % 10 == 0:
                        self.logger.log_metrics({"train_loss": current_loss, "lr": optimizer.param_groups[0]["lr"]}, step=global_step)
                    
                    pbar.set_postfix({"loss": f"{current_loss:.4f}"})
                
                # Validation
                val_metrics = self.validate(val_loader, metric_dispatcher, tokenizer, epoch)
                val_metrics["train_loss"] = total_loss / steps if steps > 0 else 0
                
                # EMA Validation
                if ema_model:
                     ema_metrics = self.validate(val_loader, metric_dispatcher, tokenizer, epoch, model_to_eval=ema_model.module)
                     for k, v in ema_metrics.items():
                         val_metrics[f"ema_{k}"] = v
                
                self.logger.log_metrics(val_metrics, step=global_step)
                print(f"Ep {epoch+1} Metrics: {val_metrics}")
                
                self.checkpointer.save(self.model.state_dict(), "last.ckpt")
                
                # Monitor Best
                monitor = early_stopping.monitor
                if monitor in val_metrics:
                    current_val = val_metrics[monitor]
                    improved = False
                    if early_stopping.mode == "min":
                        if current_val < early_stopping.best_score: improved = True
                    else:
                        if current_val > early_stopping.best_score: improved = True
                    
                    if improved:
                        self.checkpointer.save(self.model.state_dict(), "best.ckpt", is_best=True, metric_name=monitor)

                if early_stopping.on_epoch_end(self, epoch, val_metrics):
                    print("Early Stopping.")
                    break
                    
        except KeyboardInterrupt:
            print("Interrupt received. Saving checkpoint and exiting...")
            self.checkpointer.save(self.model.state_dict(), "interrupted.ckpt")
        finally:
            self.logger.close()

    def validate(self, loader, dispatcher, tokenizer, epoch, model_to_eval=None):
        model = model_to_eval if model_to_eval else self.model
        model.eval()
        dispatcher.reset()
        total_loss = 0
        steps = 0
        all_refs = []
        all_preds = []
        
        print("Running Validation...")
        with torch.no_grad():
            for i, batch in enumerate(loader):
                if "sentence" not in batch: continue
                targets = batch["sentence"]
                
                # Preprocess if needed (for Consistency with Train)
                if "token_ids" not in batch:
                     raw_txt = batch["sentence"]
                     token_ids = [torch.tensor(tokenizer.encode(t)) for t in raw_txt]
                     padded_ids = torch.nn.utils.rnn.pad_sequence(token_ids, batch_first=True, padding_value=0)
                     batch["token_ids"] = padded_ids
                
                gpu_batch = self._to_gpu(batch)
                inputs = self.task.batch_to_model_inputs(gpu_batch)
                outputs = model(inputs["x"])
                
                loss_dict = self.task.compute_loss(outputs, gpu_batch)
                total_loss += loss_dict["loss"].item()
                steps += 1
                
                # Decoding for Metrics
                preds_str = self.task.decode(outputs) # List[str]
                refs_str = batch["sentence"]
                
                # DEBUG PROBE
                if i == 0:
                     print(f"\n[Val Debug] Target: '{refs_str[0]}'")
                     print(f"[Val Debug] Pred:   '{preds_str[0]}'")
                
                all_preds.extend(preds_str)
                all_refs.extend(refs_str)

        avg_loss = total_loss / steps if steps > 0 else 0
        # Compute Aggregate Metrics
        dispatcher.update(all_refs, all_preds)
        metrics = dispatcher.compute()
        metrics["val_loss"] = avg_loss
        
        return metrics

    def _to_gpu(self, batch):
        gpu_batch = {}
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                gpu_batch[k] = v.to(self.device)
            else:
                gpu_batch[k] = v
        return gpu_batch
