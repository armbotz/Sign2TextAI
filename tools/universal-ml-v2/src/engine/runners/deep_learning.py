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
        # 1. Determine Persistent Path (Data Dir)
        import glob
        pattern = self.config["data"]["train_pattern"]
        if "*" in pattern:
            # Assuming pattern like "dir/train_*.parquet"
            data_dir = os.path.dirname(os.path.abspath(pattern.replace("\\", "/"))) 
            # replace slash for win safety before dirname? os.path handles it usually.
            # safe: os.path.dirname(pattern) works if pattern is path-like string
            data_dir = os.path.dirname(pattern)
        else:
             data_dir = os.path.dirname(pattern) if os.path.isfile(pattern) else pattern
             
        # Override tokenizer path to be in data dir
        tokenizer_path = os.path.join(data_dir, "tokenizer.json")
        self.config["data"]["tokenizer_path"] = tokenizer_path # Update config for reference
        
        tokenizer_cfg = self.config.get("preprocessing", {}).get("tokenizer", {})
        vocab_size = tokenizer_cfg.get("vocab_size", 4000)
        force_fit = tokenizer_cfg.get("force_fit", False)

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

        collate_fn = PadCollate(dim=0, divisor=4) # Ensure div-by-4 for pooling safety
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
                    
                    max_len = self.config["data"].get("max_seq_len", None)
                    min_len = self.config["data"].get("min_seq_len", None)
                    
                    train_sampler = HybridBucketSampler(
                        train_ds, 
                        batch_size=self.config["training"]["batch_size"], 
                        lengths=lengths, 
                        shuffle=True,
                        max_vram_tokens=max_vram,
                        max_len=max_len,
                        min_len=min_len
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
        # Scaler Logic
        # Use data_dir derived earlier (need to ensure scope or re-derive)
        # Re-deriving for safety as local var 'data_dir' from Init might not persist to here if lines separated?
        # Actually in same __init__, so local var `data_dir` should exist? 
        # Wait, I inserted `data_dir` variable in previous edit block. 
        # Python variables in function scope persist.
        # But to be safe and robust against code moves, I'll re-derive or use artifact dir fallback? 
        # User explicitly requested data dir.
        
        pattern = self.config["data"]["train_pattern"]
        data_dir = os.path.dirname(pattern) # Repetition safe
        
        scaler_state_path = os.path.join(data_dir, "scaler.joblib")
        
        feature_scaler = StandardScaler()
        scaler_cfg = self.config.get("preprocessing", {}).get("scaler", {})
        force_fit_scaler = scaler_cfg.get("force_fit", False)
        
        if os.path.exists(scaler_state_path) and not force_fit_scaler:
            print(f">>> SCALER STATUS: CACHED. Loading from {scaler_state_path}...")
            feature_scaler.load(scaler_state_path)
        else:
            print(f">>> SCALER STATUS: MISSING/FORCE (Force: {force_fit_scaler}). Calculating on {self.config.get('data', {}).get('train_pattern')}...")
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

        # 2.5 Augmentation Logging
        aug_cfg_log = self.config.get("data", {}).get("augmentations", {})
        if aug_cfg_log:
            print("\n--- Augmentation Enabled (GPU) ---")
            for k, v in aug_cfg_log.items():
                print(f"  {k}: {v}")
            print("----------------------------------\n")
        else:
            print("\n--- Augmentation Disabled ---\n")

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
             
             # Tokenization for Dry Run
             if "token_ids" not in cpu_batch and "sentence" in cpu_batch:
                 raw_txt = cpu_batch["sentence"]
                 token_ids = [torch.tensor(tokenizer.encode(t)) for t in raw_txt]
                 padded_ids = torch.nn.utils.rnn.pad_sequence(token_ids, batch_first=True, padding_value=0)
                 cpu_batch["token_ids"] = padded_ids
                 
             inputs = task.batch_to_model_inputs(cpu_batch) 
             dummy_input = inputs["x"]
             print(f"Dry Run Input Shape: {dummy_input.shape}")
        except Exception as e:
             print(f"Warning: Could not fetch batch for Dry Run ({e}). Dimensions must be explicit.")
        
        model = build_model(self.config["model"], dummy_input)
        self.model = model.to(device)
        
        # 3.1 Partial Loading (Fine-tuning)
        pretrained_path = self.config["training"].get("pretrained_encoder_path", None)
        if pretrained_path:
             if os.path.exists(pretrained_path):
                 print(f"Loading Pretrained Encoder from {pretrained_path}...")
                 checkpoint = torch.load(pretrained_path, map_location=device)
                 state_dict = checkpoint['state_dict'] if 'state_dict' in checkpoint else checkpoint
                 
                 # Logic: Map 'layers.i' from checkpoint (MAE Sequential) to 'encoder.layers.i' (EncDec)
                 # Only load if the target key exists in current model.
                 new_state_dict = {}
                 current_model_dict = self.model.state_dict()
                 
                 debug_mapped = []
                 
                 for k, v in state_dict.items():
                     # Case 1: Checkpoint is flat 'layers.0...'
                     if k.startswith("layers."):
                         # Try 'encoder.' (Standard) or 'video_encoder.' (Dual)
                         prefixes = ["encoder.", "video_encoder."]
                         mapped = False
                         for p in prefixes:
                             new_key = p + k
                             if new_key in current_model_dict:
                                 # Verify shape match?
                                 if current_model_dict[new_key].shape == v.shape:
                                     new_state_dict[new_key] = v
                                     debug_mapped.append(f"{k} -> {new_key}")
                                     mapped = True
                                     break
                         
                         if not mapped:
                             pass # No match found
                         
                     # Case 2: Checkpoint already has 'encoder.' (unlikely based on inspection)
                     elif k.startswith("encoder."):
                         if k in current_model_dict:
                             new_state_dict[k] = v
                 
                 if new_state_dict:
                     missing, unexpected = self.model.load_state_dict(new_state_dict, strict=False)
                     print(f"Pretrained Weights Loaded. Mapped {len(new_state_dict)} layers.")
                     # print(f"Sample Mappings: {debug_mapped[:3]}")
                 else:
                     print("Warning: No matching keys found. Checkpoint format might differ from Model.")
                     print(f"Checkpoint Keys (First 5): {list(state_dict.keys())[:5]}")
                     print(f"Model Keys (First 5): {list(current_model_dict.keys())[:5]}")
             else:
                 print(f"Warning: Pretrained path {pretrained_path} does not exist.")
        
        optimizer = optim.AdamW(self.model.parameters(), lr=self.config["training"]["lr"])
        
        # Scheduler
        from src.engine.scheduler import LRScheduler
        scheduler_cfg = self.config["training"].get("scheduler", {})
        
        # Adjust T_max from Epochs to Steps
        if scheduler_cfg:
             logical_bs = self.config["training"].get("logical_batch_size", self.config["training"]["batch_size"])
             # Be careful, train_ds might be lazy or shards.
             # bucket sampler knows length.
             if isinstance(train_ds, (list, tuple)): d_len = len(train_ds)
             elif hasattr(train_ds, "__len__"): d_len = len(train_ds)
             else: d_len = 31084 # Hardcode fallback or warn?
             
             steps_per_epoch = d_len // logical_bs
             print(f"Scheduler: Detected {steps_per_epoch} steps per epoch (Dataset: {d_len}, LogicalBS: {logical_bs}).")
             
             # Sequential support
             if scheduler_cfg.get("type") == "sequential":
                  warmup_steps = 0
                  for s in scheduler_cfg.get("schedulers", []):
                       if s["type"] == "linear_warmup":
                            warmup_steps = s.get("warmup_steps", 1000)
                       elif s["type"] == "cosine":
                            # Convert Epochs to Steps, subtracting warmup
                            t_max_epochs = s.get("T_max", 100)
                            # Assume if < 1000 it is epochs?
                            if t_max_epochs < 1000:
                                 total_steps = t_max_epochs * steps_per_epoch
                                 s["T_max"] = total_steps - warmup_steps
                                 print(f"Scheduler: Converted T_max {t_max_epochs} epochs -> {s['T_max']} steps (minus {warmup_steps} warmup).")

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
                # Encoder Freezing Logic
                freeze_epochs = self.config["training"].get("freeze_encoder_epochs", 0)
                if hasattr(self.model, "encoder"):
                    should_freeze = epoch < freeze_epochs
                    for param in self.model.encoder.parameters():
                        param.requires_grad = not should_freeze
                    status = "FROZEN" if should_freeze else "UNFROZEN"
                    print(f"Epoch {epoch+1}: Encoder is {status}")
                
                # Decoder Masking Schedule
                dec_mask_cfg = self.config["training"].get("decoder_masking", {})
                if dec_mask_cfg:
                     current_prob = dec_mask_cfg.get("initial_prob", 0.0)
                     schedule = dec_mask_cfg.get("schedule", [])
                     # Find latest applicable probability
                     for item in schedule:
                         if epoch >= item["epoch"]:
                             current_prob = item["prob"]
                     
                     # Update Task Logic
                     # task is self.task (assigned in line 285)
                     if hasattr(self, "task"):
                         self.task.decoder_mask_prob = current_prob
                         if epoch % 5 == 0: # Log occasionally
                             print(f"Decoder Mask Prob: {current_prob}")
                     else:
                         print("Warning: self.task not found for decoder masking.")
                     
                self.model.train()
                total_loss = 0
                steps = 0
                
                # EMA Update
                if ema_model:
                     # Update function can be called after optimizer step.
                     pass

                pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
                for i, batch in enumerate(pbar):
                    try:
                        # Tokenization (On-fly fallback if no BPE or if needed)
                        if "token_ids" not in batch and "sentence" in batch:
                            raw_txt = batch["sentence"]
                            token_ids = [torch.tensor(tokenizer.encode(t)) for t in raw_txt]
                            padded_ids = torch.nn.utils.rnn.pad_sequence(token_ids, batch_first=True, padding_value=0)
                            batch["token_ids"] = padded_ids

                        # 1. To GPU
                        gpu_batch = self._to_gpu(batch)
                        
                        optimizer.zero_grad()
                        
                        # Forward with AMP
                        with autocast(dtype=torch.bfloat16 if use_bf16 else torch.float16, enabled=use_amp):
                            inputs = task.batch_to_model_inputs(gpu_batch)
                            
                            # Preprocess (Scale + Augment)
                            self._preprocess_inputs(inputs, gpu_batch, training=True)
                            
                            # NaN Check Input
                            if torch.isnan(inputs["x"]).any():
                                print(f"Warning: NaN detected in INPUT batch. Skipping.")
                                continue

                            outputs = self.model(**inputs)
                            loss_dict = task.compute_loss(outputs, gpu_batch)
                            loss = loss_dict["loss"]
                            
                            if torch.isnan(loss):
                                print(f"Warning: NaN detected in LOSS batch. Skipping.")
                                continue
                            
                            # Gradient Accumulation Scaling
                            logical_bs = self.config["training"].get("logical_batch_size", self.config["training"]["batch_size"])
                            physical_bs = inputs["x"].shape[0] # Actual batch size
                            
                            # We implement "Weighted Accumulation"
                            if not hasattr(self, "samples_accumulated"): self.samples_accumulated = 0
                            
                            # Scale loss up to Sum
                            loss_sum = loss * physical_bs
                            
                            if scaler:
                                 scaler.scale(loss_sum).backward()
                            else:
                                 loss_sum.backward()
                            
                            self.samples_accumulated += physical_bs
                    except RuntimeError as e:
                        if "out of memory" in str(e):
                            print("WARNING: OOM in training step. Skipping batch.")
                            torch.cuda.empty_cache()
                            continue
                        else:
                            raise e
                    except Exception as e:
                        print(f"Error in training step {i}: {e}. Skipping batch.")
                        continue
                        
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
                        
                        # Gradient Clipping
                        grad_clip = self.config["training"].get("gradient_clip_val", 0.0)
                        if grad_clip > 0:
                            torch.nn.utils.clip_grad_norm_(self.model.parameters(), grad_clip)
                        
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
                # Clear cache before validation to reduce fragmentation impact
                torch.cuda.empty_cache()
                
                val_metrics = self.validate(val_loader, metric_dispatcher, tokenizer, epoch)
                val_metrics["train_loss"] = total_loss / steps if steps > 0 else 0
                
                # EMA Validation
                if ema_model:
                     ema_metrics = self.validate(val_loader, metric_dispatcher, tokenizer, epoch, model_to_eval=ema_model.module)
                     for k, v in ema_metrics.items():
                         val_metrics[f"ema_{k}"] = v
                
                # Clear cache after validation before resuming training
                torch.cuda.empty_cache()
                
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
                
                # Apply Scaler (No Augmentation)
                self._preprocess_inputs(inputs, gpu_batch, training=False)
                
                outputs = model(**inputs)
                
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

    def _preprocess_inputs(self, inputs, batch, training=True):
        """
        Applies StandardScaler and Augmentations (if training).
        Also stores clean targets for MAE if needed.
        """
        # 1. StandardScaler
        scaler_cfg = self.config.get("preprocessing", {}).get("scaler", {})
        use_scaler = scaler_cfg.get("enabled", True)

        if use_scaler and self.feature_scaler.fitted:
             if not hasattr(self, "scaler_mean"):
                 self.scaler_mean = torch.tensor(self.feature_scaler.scaler.mean_, dtype=torch.float32, device=self.device)
                 std_np = self.feature_scaler.scaler.scale_
                 self.scaler_std = torch.tensor(std_np, dtype=torch.float32, device=self.device)
             
             # Apply
             if "x" in inputs:
                inputs["x"] = (inputs["x"] - self.scaler_mean) / (self.scaler_std + 1e-4)

        # 2. MAE Target Capture (Post-Scale, Pre-Aug)
        task_type = self.config["task"].get("type", "classification")
        if task_type == "masked_reconstruction" and "x" in inputs:
            # Save Clean Scaled Keypoints as Target
            # TRANSFORM: 1147 -> 860 -> (86, 10) -> (86, 4) -> 344
            clean_x = inputs["x"].clone()
            
            # 1. Slice useful features (0-860)
            if clean_x.shape[-1] >= 860:
                clean_x = clean_x[..., :860]
                
                # 2. Reshape (B, T, 86, 10)
                B, T, _ = clean_x.shape
                clean_x = clean_x.view(B, T, 86, 10)
                
                # 3. Select Indices [0, 1, 2, 9] (X, Y, Z, Conf)
                indices = [0, 1, 2, 9]
                clean_x = clean_x[..., indices] # (B, T, 86, 4)
                
                # 4. Flatten (B, T, 344)
                clean_x = clean_x.view(B, T, -1)
                
            batch["clean_keypoints"] = clean_x

        # 3. Augmentation (Train Only)
        if training:
            aug_cfg = self.config.get("data", {}).get("augmentations", {})
            if aug_cfg and "x" in inputs:
                # Noise
                sigma = aug_cfg.get("noise_sigma", 0.0)
                if sigma > 0:
                    from src.data.augmentation.signal import GaussianNoise
                    noise_aug = GaussianNoise(sigma)
                    inputs["x"] = noise_aug(inputs["x"])
                
                # Scale
                scale_range = aug_cfg.get("scale_range", None)
                if scale_range and isinstance(scale_range, (list, tuple)):
                    from src.data.augmentation.geometric import RandomScale
                    scaler_aug = RandomScale(scale_range)
                    inputs["x"] = scaler_aug(inputs["x"])

                # Masking
                mask_prob = aug_cfg.get("masking_prob", 0.0)
                num_masks = aug_cfg.get("masking_num_masks", 2)
                if mask_prob > 0:
                    from src.data.augmentation.signal import TimeMask
                    masker = TimeMask(max_mask_ratio=mask_prob, num_masks=num_masks)
                    inputs["x"] = masker(inputs["x"])
