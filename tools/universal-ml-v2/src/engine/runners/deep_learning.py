import torch
import torch.optim as optim
from torch.utils.data import DataLoader, RandomSampler
from typing import Dict, Any, Optional
from tqdm import tqdm
import os
import collections
import time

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
            tokenizer = TokenizerWrapper()
            tokenizer.load(tokenizer_path)
        # 1. Load Tokenizer
        tokenizer_cfg = self.config.get("preprocessing", {}).get("tokenizer", {})
        vocab_size = tokenizer_cfg.get("vocab_size", 4000)
        force_fit = tokenizer_cfg.get("force_fit", False)
        
        tokenizer_path = self.config["data"]["tokenizer_path"]
        tokenizer = TokenizerWrapper(vocab_size=vocab_size)
        
        if os.path.exists(tokenizer_path) and not force_fit:
             print(f"Loading tokenizer from {tokenizer_path}...")
             tokenizer.load(tokenizer_path)
        else:
             print(f"Training tokenizer (Force Fit: {force_fit})...")
             # Collect all text
             import glob
             files = glob.glob(self.config["data"]["train_pattern"])
             if not files:
                 print("Error: No files to train tokenizer.")
                 tokenizer = IdentityTokenizer()
             else:
                 # Pass list of files to read_table via Preprocessing?
                 # Preprocessing `fit_on_parquet` calls `pq.read_table(parquet_path)`.
                 # If we pass a list, read_table works.
                 tokenizer.fit_on_parquet(files, vocab_size=vocab_size) 
                 
                 # Save
                 if tokenizer_path:
                     os.makedirs(os.path.dirname(tokenizer_path), exist_ok=True)
                     tokenizer.save(tokenizer_path)
                     print(f"Tokenizer saved to {tokenizer_path}")

        train_ds = ParquetDataset(
            glob_pattern=self.config["data"]["train_pattern"],
            feature_columns=list(self.config["task"].get("input_mapping", {}).values()),
            target_column="sentence",
            split="train"
        )
        
        val_pattern = self.config["data"].get("val_pattern")
        val_ds = ParquetDataset(val_pattern, target_column="sentence", split="val") if val_pattern else train_ds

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
                    if not lengths:
                         raise ValueError("Column 'length' not found in dataset. Cannot use BucketSampler.")
                    from src.data.loader import HybridBucketSampler
                    
                    # Pass Dynamic Batching Config
                    max_vram = self.config["training"].get("max_vram_tokens", None)
                    if max_vram == "Auto": max_vram = None # Handle default string
                    
                    train_sampler = HybridBucketSampler(
                        train_ds, 
                        batch_size=self.config["training"]["batch_size"], 
                        lengths=lengths, 
                        shuffle=True,
                        max_vram_tokens=max_vram
                    )
                    print(f"BucketSampler initialized with {len(lengths)} items. Max VRAM Tokens: {max_vram}")
                else:
                    raise ValueError("Dataset does not support get_column. Cannot use BucketSampler.")
            except Exception as e:
                 print(f"BucketSampler init failed: {e}. Strict mode enabled: Exiting.")
                 raise e
        else:
            train_sampler = RandomSampler(train_ds)

        if sampler_type == "bucket":
            # ... (Sampler Init Code Logic kept same in previous block, just changing usage)
            
            # Using Batch Sampler
            train_loader = DataLoader(
                 train_ds,
                 batch_sampler=train_sampler, # Dynamic Batches
                 num_workers=num_workers,
                 collate_fn=collate_fn,
                 pin_memory=True,
                 persistent_workers=(num_workers > 0)
            )
        else:
            # Standard Random Sampler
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
        
        # Validation Sampler (Strict Dynamic Batching)
        if sampler_type == "bucket":
             print("Initializing Validation BucketSampler...")
             from src.data.loader import HybridBucketSampler
             
             # Metric: Ensure we get lengths
             if hasattr(val_ds, "get_column"):
                 val_lengths = val_ds.get_column("length")
             else:
                 print("Warning: Val Dataset has no get_column. Iterating for lengths...")
                 val_lengths = [len(x["keypoints"]) for x in val_ds]

             val_max_vram = self.config["training"].get("max_vram_tokens", None)
             
             val_sampler = HybridBucketSampler(
                val_ds,
                batch_size=self.config["training"]["batch_size"],
                lengths=val_lengths,
                shuffle=False, 
                max_vram_tokens=val_max_vram
             )
             
             # Use Batch Sampler
             val_loader = DataLoader(
                val_ds,
                batch_sampler=val_sampler,
                num_workers=num_workers, # Lower workers for val to save overhead? No, keep same.
                collate_fn=collate_fn,
                pin_memory=True,
                persistent_workers=(num_workers > 0)
             )
        else:
             print("Validation: Using Static Batch Size (Risk of OOM if sequences vary).")
             val_loader = DataLoader(
                  val_ds,
                  batch_size=self.config["training"]["batch_size"], 
                  shuffle=False,
                  num_workers=num_workers,
                  collate_fn=collate_fn,
                  pin_memory=True,
                  persistent_workers=(num_workers > 0)
             )
        
        
        
        # Scaler Logic
        
        # Scaler Logic
        scaler_state_path = os.path.join(self.io.artifact_dir, "scaler.joblib")
        
        feature_scaler = StandardScaler()
        if os.path.exists(scaler_state_path):
            print(f">>> SCALER STATUS: CACHED. Loading from {scaler_state_path}...")
            feature_scaler.load(scaler_state_path)
        else:
            print(f">>> SCALER STATUS: MISSING. Calculating new Scaler on {self.config.get('data', {}).get('train_pattern')}...")
            # Get list of files from pattern
            import glob
            files = glob.glob(self.config["data"]["train_pattern"])
            if not files: 
                 print("Warning: No train files found for Scaler fit.")
            else:
                 feature_scaler.fit(files, feature_column="keypoints")
                 feature_scaler.save(scaler_state_path)
                 print(f">>> SCALER SAVED to {scaler_state_path}")
        
        # We need to inject this scaler into the data loader or transform batches?
        # Currently PadCollate or ParquetDataset doesn't use it. 
        # Runner loop doesn't use it. 
        # Master Plan: "everything that transforms data before GPU... PreprocessorManager"
        # We missed injecting the scaler into the pipeline!
        # Quick Fix: Add transform to training loop `gpu_batch = self._to_gpu(batch)` or `inputs = ...`?
        # Ideally, Dataset or Collate should do it?
        # Or Runner does it explicitly.
        # Let's do it in Runner loop for now to be explicit.
        self.feature_scaler = feature_scaler

        # 3. Setup Task & Model
        print("Initializing Task and Model...")
        task = TaskAdapter(self.config["task"])
        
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
                print("AMP Enabled: Using BFloat16 (Native, No GradScaler required)")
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
                        
                        # Apply Scaler (CPU vs GPU? Sklearn is CPU. GPU batch is on GPU)
                        # Sklearn scaler on GPU tensor? No.
                        # Need to partial_fit on CPU, transform on CPU?
                        # Or reimplement transform in Torch?
                        # (x - mean) / std.
                        # SimpleScaler/StandardScaler in preprocessing.py uses sklearn.
                        # Sklearn transform expects numpy.
                        # If we wait until here (gpu_batch), it's too late for sklearn.
                        # MUST BE DONE IN DATASET or CPU Loop.
                        # But Dataset is parallel workers. Passing scaler to workers is pickled.
                        
                        # For now, let's do it on CPU batch before to_gpu?
                        # batch["keypoints"] is List[Tensor] or Tensor?
                        # PadCollate returns Tensor (B, T, C).
                        # We can convert to numpy, scale, back to tensor? SLOW.
                        
                        # Apply Scaler
                        # Check config first in case user disabled it
                        scaler_cfg = self.config.get("preprocessing", {}).get("scaler", {})
                        use_scaler = scaler_cfg.get("enabled", True)

                        if use_scaler and self.feature_scaler.fitted:
                             # Convert sklearn params to torch
                             if not hasattr(self, "scaler_mean"):
                                 # SAFETY: Handle cases where std is 0 or very small
                                 self.scaler_mean = torch.tensor(self.feature_scaler.scaler.mean_, dtype=torch.float32, device=self.device)
                                 # Add epsilon to stored scaler_std as well to be safe
                                 std_np = self.feature_scaler.scaler.scale_
                                 self.scaler_std = torch.tensor(std_np, dtype=torch.float32, device=self.device)
                             
                             # inputs["x"] is (B, T, C)
                             # Apply Normalization: (x - mean) / (std + eps)
                             # eps=1e-5 to prevent NaN if feature is constant 0
                             inputs["x"] = (inputs["x"] - self.scaler_mean) / (self.scaler_std + 1e-5)

                        outputs = self.model(inputs["x"])
                        loss_dict = task.compute_loss(outputs, gpu_batch)
                        loss = loss_dict["loss"]
                        
                        # Gradient Accumulation Scaling
                        # accumulate_grad_batches = logical / physical (approx)
                        # Actually we can just accumulate until we hit N samples or dynamic steps?
                        # Simpler: Config `logical_batch_size`
                        logical_bs = self.config["training"].get("logical_batch_size", self.config["training"]["batch_size"])
                        physical_bs = inputs["x"].shape[0] # Actual batch size
                        
                        # We want to emulate `logical_bs`.
                        # Since physical_bs is dynamic, standard "every N steps" is inaccurate.
                        # Robust way: Accumulate until `items_seen >= logical_bs`.
                        
                    # Backward (Scaled)
                    # Note: We must scale loss by (physical / logical) or 1/accum_steps?
                    # If we sum gradients over K steps to reach LogicalBS, then we should divide by K?
                    # But K varies.
                    # Standard practice for dynamic batching:
                    # Normalize by Total Tokens in Logical Batch? Or just simplistic "Accumulate N Steps"?
                    # Let's do simple "Accumulate N Steps" assuming average batch size? 
                    # No, user wants Robust.
                    
                    # Method: Track `current_logical_accum`.
                    # But backward() must be called immediately for graph freeing.
                    # We need to know the scaling factor *before* backward?
                    # Or we just sum gradients and then scale optimizer step? Adam doesn't care about scale if lr is adjusted? 
                    # No, gradients must be averaged.
                    
                    # Approximated Accumulation:
                    # Target Accumulation Steps = logical_bs / items_in_batch 
                    # If logical=256, current=64, we need ~4 steps.
                    # Scale loss by 1/4?
                    # If we don't know the NEXT batch size, we can't perfectly normalize.
                    # Standard approach: Accumulate gradients sum, then divide by N_accum at step().
                    # WRONG. PyTorch `backward()` adds to .grad.
                    # So we just compute `loss.backward()`? 
                    # If we do `loss = Mean(Batch)`, and we sum 4 batches -> Sum(Means).
                    # We want Mean(All 4 Batches) = Sum(Sums) / TotalSamples.
                    # = Sum(Mean * BatchSize) / TotalSamples.
                    
                    # Let's stick to "Fixed Step Accumulation" for simplicity and stability first?
                    # Assuming Avg Batch ~ 32. Logical = 256. Accum = 8 steps.
                    # This is brittle with Dynamic Batching.
                    
                    # Better Plan: Update weights if `samples_since_update >= logical_bs`.
                    # Scaling:
                    # Loss is unscaled (Mean reduction default).
                    # We want to contribute `BatchSize` weight to the accumulation.
                    # weighted_loss = loss * physical_bs
                    # weighted_loss.backward() -> Gradients are Sum of LogLikelihoods.
                    # At Checkpoint:
                    # Final Grad = Sum(Grads) / Total_Samples_Accumulated.
                    # So: for p in model.parameters(): p.grad /= total_samples
                    # optimizer.step()
                    
                    # Let's implement this "Weighted Accumulation" for mathematical correctness.
                    
                    if not hasattr(self, "samples_accumulated"): self.samples_accumulated = 0
                    
                    # Scale loss up to Sum, so .grad accumulates Sums
                    # Default loss is Mean.
                    # loss (Mean) * BatchSize = Sum.
                    loss_sum = loss * physical_bs
                    
                    if scaler:
                         scaler.scale(loss_sum).backward()
                    else:
                         loss_sum.backward()
                    
                    self.samples_accumulated += physical_bs
                    
                    # Step Condition
                    if self.samples_accumulated >= logical_bs:
                        
                        # Normalize Gradients by Total Samples
                        # Unscale first if AMP
                        if scaler:
                            scaler.unscale_(optimizer)
                        
                        # Manual Div
                        for p in self.model.parameters():
                            if p.grad is not None:
                                p.grad /= self.samples_accumulated
                        
                        # Clip
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                        
                        if scaler:
                            scaler.step(optimizer)
                            scaler.update()
                        else:
                            optimizer.step()
                            
                        optimizer.zero_grad()
                        self.samples_accumulated = 0
                        
                        if ema_model:
                             ema_model.update_parameters(self.model)
                        
                        if scheduler: scheduler.step() # Step per logical batch
                    
                    # Logging (Smoothed)
                    # Log the *step* loss? 
                    current_loss = loss.item() # This is Local Mean Batch Loss
                    total_loss += current_loss
                    steps += 1
                    # global_step counts forward passes or updates? Usually updates.
                    # Let's count forward passes for logging frequency?
                    global_step += 1
                    
                    if global_step % 10 == 0:
                        lps = 1.0 / (time.time() - getattr(self, "last_log_time", time.time()) + 1e-6) * 10 
                        self.last_log_time = time.time()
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
        from tqdm import tqdm
        with torch.no_grad():
            for i, batch in enumerate(tqdm(loader, desc="Validation")):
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
                preds_str = self.task.decode(outputs, tokenizer) # List[str]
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
