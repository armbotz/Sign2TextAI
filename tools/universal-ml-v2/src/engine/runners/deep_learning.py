import torch
import torch.optim as optim
from torch.utils.data import DataLoader, RandomSampler
from typing import Dict, Any, Optional
from tqdm import tqdm

from src.engine.runners.base import AbstractRunner
from src.core.registry import Registry
from src.modeling.meta_arch import SequentialMetaModel
from src.data.io import ParquetDataset
from src.data.loader import PadCollate
from src.data.preprocessing import SimpleScaler, IdentityTokenizer
from src.engine.task_adapter import TaskAdapter

class SimpleTrainer(AbstractRunner):
    """
    Increment 1 Baseline Trainer.
    Logic: Load -> Forward -> Loss -> Backward -> Step.
    """
    def run(self):
        # 1. Setup Data
        print("Initializing Data...")
        # Constraint: Identity Tokenizer for now
        tokenizer = IdentityTokenizer()
        
        # Load Datasets
        train_ds = ParquetDataset(
            glob_pattern=self.config["data"]["train_pattern"],
            feature_columns=list(self.config["task"].get("input_mapping", {}).values()),
            target_column="sentence" # Force 'sentence' for Incr 1 (Tokenization happens in loop)
        )
        
        # Constraint: num_workers=0, RandomSampler
        collate_fn = PadCollate(dim=0) # Pad time dim
        train_loader = DataLoader(
             train_ds,
             batch_size=self.config["training"]["batch_size"],
             sampler=RandomSampler(train_ds),
             num_workers=0,
             collate_fn=collate_fn
        )
        
        # 2. Setup Model
        print("Initializing Model...")
        model_cfg = self.config["model"]["layers"]
        model = SequentialMetaModel(model_cfg)
        
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(device)
        print(f"Model moved to {device}")
        
        # 3. Setup Task & Opt
        task = TaskAdapter(self.config["task"])
        # Move loss to device? CrossEntropyLoss is stateless usually, but good practice.
        task.loss_fn = task.loss_fn.to(device)
        
        optimizer = optim.AdamW(model.parameters(), lr=self.config["training"]["lr"])
        
        # 4. Loop
        epochs = self.config["training"]["max_epochs"]
        print(f"Starting training for {epochs} epochs...")
        
        model.train()
        for epoch in range(epochs):
            total_loss = 0
            steps = 0
            
            pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
            for batch in pbar:
                # Preprocess Batch?
                # Actually, PadCollate returns padded tensors.
                # But targets are strings in 'sentence'. We need to tokenize them HERE for Incr 1?
                # Or did we do it in Collate? The plan said Collate constraint.
                # Let's do it here for simplicity since Collate is generic.
                
                # Tokenize Targets
                if "token_ids" not in batch:
                     # manual tokenization
                     raw_txt = batch["sentence"] # List of str
                     token_ids = [torch.tensor(tokenizer.encode(t)) for t in raw_txt]
                     # Pad
                     padded_ids = torch.nn.utils.rnn.pad_sequence(token_ids, batch_first=True, padding_value=0)
                     batch["token_ids"] = padded_ids
                
                # Move to GPU
                # batch is a dict of Tensors (mostly)
                gpu_batch = {}
                for k, v in batch.items():
                    if isinstance(v, torch.Tensor):
                        gpu_batch[k] = v.to(device)
                    else:
                        gpu_batch[k] = v # Keep strings/metadata on CPU
                
                # Forward
                inputs = task.batch_to_model_inputs(gpu_batch) # {"x": ...}
                outputs = model(inputs["x"]) # {"out": ...}
                
                # Loss
                loss_dict = task.compute_loss(outputs, gpu_batch)
                loss = loss_dict["loss"]
                
                # Backward
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                # Log
                current_loss = loss.item()
                total_loss += current_loss
                steps += 1
                pbar.set_postfix({"loss": f"{current_loss:.4f}"})
            
            print(f"Epoch {epoch+1} Avg Loss: {total_loss/steps:.4f}")
