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
from src.modeling.meta_arch import SequentialMetaModel
from src.data.io import ParquetDataset
from src.data.loader import PadCollate
from src.data.preprocessing import SimpleScaler, IdentityTokenizer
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
            root_dir=self.output_dir # passed from scripts/train.py usually
        )
        self.logger = TensorboardLogger(self.io.log_dir)
        self.checkpointer = Checkpointer(self.io.ckpt_dir)
        
        # 2. Setup Data
        print("Initializing Data...")
        tokenizer = IdentityTokenizer()
        
        train_ds = ParquetDataset(
            glob_pattern=self.config["data"]["train_pattern"],
            feature_columns=list(self.config["task"].get("input_mapping", {}).values()),
            target_column="sentence"
        )
        
        # Validation Split?
        # For now, simplistic: use same ds or separate pattern
        val_pattern = self.config["data"].get("val_pattern")
        if val_pattern:
            val_ds = ParquetDataset(val_pattern, target_column="sentence")
        else:
            print("Warning: No validation pattern found. Using Train as Val (Sanity Check Only).")
            val_ds = train_ds

        collate_fn = PadCollate(dim=0)
        
        # Constraint: num_workers=4
        num_workers = self.config["data"].get("num_workers", 4)
        
        train_loader = DataLoader(
             train_ds,
             batch_size=self.config["training"]["batch_size"],
             sampler=RandomSampler(train_ds),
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
        
        # 3. Setup Model & Task
        print("Initializing Model...")
        model_cfg = self.config["model"]["layers"]
        model = SequentialMetaModel(model_cfg)
        
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device
        self.model = model.to(device)
        print(f"Model moved to {device}")
        
        task = TaskAdapter(self.config["task"])
        if hasattr(task, "loss_fn"): task.loss_fn = task.loss_fn.to(device)
        self.task = task
        
        optimizer = optim.AdamW(self.model.parameters(), lr=self.config["training"]["lr"])
        
        # 4. Utilities
        metrics_cfg = self.config.get("metrics", [])
        metric_dispatcher = MetricDispatcher(metrics_cfg)
        
        early_stopping = EarlyStopping(
            monitor=self.config["training"].get("early_stopping", {}).get("monitor", "val_loss"),
            patience=self.config["training"].get("early_stopping", {}).get("patience", 10),
            mode=self.config["training"].get("early_stopping", {}).get("mode", "min")
        )
        
        ModelSummary().on_train_start(self)
        
        # 5. Loop
        epochs = self.config["training"]["max_epochs"]
        global_step = 0
        
        print(f"Starting training for {epochs} epochs...")
        
        try:
            for epoch in range(epochs):
                self.model.train()
                total_loss = 0
                steps = 0
                
                pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
                for batch in pbar:
                    # Tokenization on the fly (Temporary Incr 1/2 logic)
                    if "token_ids" not in batch and "sentence" in batch:
                         raw_txt = batch["sentence"]
                         token_ids = [torch.tensor(tokenizer.encode(t)) for t in raw_txt]
                         padded_ids = torch.nn.utils.rnn.pad_sequence(token_ids, batch_first=True, padding_value=0)
                         batch["token_ids"] = padded_ids

                    gpu_batch = self._to_gpu(batch)
                    
                    inputs = task.batch_to_model_inputs(gpu_batch)
                    outputs = self.model(inputs["x"])
                    
                    loss_dict = task.compute_loss(outputs, gpu_batch)
                    loss = loss_dict["loss"]
                    
                    optimizer.zero_grad()
                    loss.backward()
                    # Gradient Clipping would go here
                    optimizer.step()
                    
                    # Logging
                    current_loss = loss.item()
                    total_loss += current_loss
                    steps += 1
                    global_step += 1
                    
                    if global_step % 10 == 0:
                        self.logger.log_metrics({"train_loss": current_loss}, step=global_step)
                    
                    pbar.set_postfix({"loss": f"{current_loss:.4f}"})
                
                # Validation
                val_metrics = self.validate(val_loader, metric_dispatcher, tokenizer, epoch)
                val_metrics["train_loss"] = total_loss / steps if steps > 0 else 0
                
                # Log Epoch Metrics
                self.logger.log_metrics(val_metrics, step=global_step)
                print(f"Ep {epoch+1} Metrics: {val_metrics}")
                
                # Checkpointing
                self.checkpointer.save(
                    state_dict=self.model.state_dict(),
                    filename="last.ckpt"
                )
                
                # Save Best (based on monitor)
                monitor = early_stopping.monitor
                if monitor in val_metrics:
                    # Check if best (logic is inside Checkpointer usually, but we do it manually here for simplicity/control)
                    current_val = val_metrics[monitor]
                    improved = False
                    if early_stopping.mode == "min":
                        if current_val < early_stopping.best_score: improved = True
                    else:
                        if current_val > early_stopping.best_score: improved = True
                    
                    if improved:
                        self.checkpointer.save(self.model.state_dict(), "best.ckpt", is_best=True, metric_name=monitor)

                # Early Stopping
                if early_stopping.on_epoch_end(self, epoch, val_metrics):
                    print("Early Stopping.")
                    break
                    
        except KeyboardInterrupt:
            print("Interrupt received. Saving checkpoint and exiting...")
            self.checkpointer.save(self.model.state_dict(), "interrupted.ckpt")
            
        finally:
            self.logger.close() # Close TB writer

    def validate(self, loader, dispatcher, tokenizer, epoch):
        self.model.eval()
        total_loss = 0
        steps = 0
        all_refs = []
        all_preds = []
        
        print("Running Validation...")
        with torch.no_grad():
            for batch in loader:
                if "token_ids" not in batch and "sentence" in batch:
                     raw_txt = batch["sentence"]
                     token_ids = [torch.tensor(tokenizer.encode(t)) for t in raw_txt]
                     padded_ids = torch.nn.utils.rnn.pad_sequence(token_ids, batch_first=True, padding_value=0)
                     batch["token_ids"] = padded_ids
                
                gpu_batch = self._to_gpu(batch)
                inputs = self.task.batch_to_model_inputs(gpu_batch)
                outputs = self.model(inputs["x"])
                
                loss_dict = self.task.compute_loss(outputs, gpu_batch)
                total_loss += loss_dict["loss"].item()
                steps += 1
                
                # Decoding for Metrics
                preds_str = self.task.decode(outputs) # List[str]
                refs_str = batch["sentence"]
                
                all_preds.extend(preds_str)
                all_refs.extend(refs_str)

        avg_loss = total_loss / steps if steps > 0 else 0
        # Compute Aggregate Metrics
        metrics = dispatcher.update(all_refs, all_preds)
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
