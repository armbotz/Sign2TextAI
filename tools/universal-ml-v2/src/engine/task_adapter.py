import torch
import torch.nn as nn
from typing import Dict, Any

class TaskAdapter:
    """
    Decouples the generic training loop from specific dataset/model mapping.
    """
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.input_mapping = config.get("input_mapping", {})
        self.target_mapping = config.get("target_mapping", {})
        self.loss_fn = nn.CrossEntropyLoss()
        
        # Decoder for Validation (Mock Identity for now)
        # In Incr 3 this will use the central Tokenizer
        self.inv_vocab = {i: chr(i) for i in range(128)} # Match IdentityTokenizer

    def decode(self, model_output: Dict[str, torch.Tensor], tokenizer=None) -> list[str]:
        """
        Decodes logits to strings.
        Supports CTC Greedy Decoding.
        """
        logits = model_output.get("out") # (B, T, V) usually
        
        # Greedy Decode
        preds = torch.argmax(logits, dim=-1) # (B, T)
        
        decoded_strings = []
        for i in range(preds.shape[0]):
            indices = preds[i].tolist()
            
            # CTC Deduplication & Blank Removal
            # Blank is 0
            clean_ids = []
            prev = -1
            for idx in indices:
                if idx != prev and idx != 0:
                    clean_ids.append(idx)
                prev = idx
            
            if tokenizer:
                # Use real tokenizer
                decoded_strings.append(tokenizer.decode(clean_ids))
            else:
                # Fallback to internal ASCII map (Legacy/Debug)
                chars = [self.inv_vocab.get(idx, "") for idx in clean_ids]
                decoded_strings.append("".join(chars))
            
        return decoded_strings

    def batch_to_model_inputs(self, batch: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        """
        Extracts inputs from batch based on input_mapping.
        """
        inputs = {}
        # Default fallback
        if not self.input_mapping:
            # Assume 'keypoints' is what we want?
            if "keypoints" in batch:
                inputs["x"] = batch["keypoints"]
            return inputs

        for model_key, batch_key in self.input_mapping.items():
            if batch_key in batch:
                inputs[model_key] = batch[batch_key]
        return inputs

    def compute_loss(self, model_output: Dict[str, torch.Tensor], batch: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        """
        Computes loss.
        """
        # 1. Get Logits
        logits = model_output.get("out")
        
        # 2. Get Targets
        # Map generic 'targets' key to whatever is in the batch (e.g. 'token_ids')
        target_key = self.target_mapping.get("targets", "token_ids")
        if target_key not in batch:
            raise ValueError(f"Target key '{target_key}' not found in batch. Available: {batch.keys()}")
            
        targets = batch[target_key]
        

        # 3. Compute Loss
        task_type = self.config.get("type", "classification")
        
        if task_type in ["sequence_translation", "ctc"]:
            # Use CTC Loss
            # Logits: (B, T, V) -> (T, B, V) for CTC
            if not hasattr(self, "ctc_loss_fn"):
                self.ctc_loss_fn = nn.CTCLoss(blank=0, zero_infinity=True)
                
            logits = model_output.get("out")
            logits = logits.permute(1, 0, 2) # (T, B, V)
            logits = nn.functional.log_softmax(logits, dim=2)
            
            targets = batch["token_ids"] # (B, S) padded
            
            # Input Lengths (Features)
            # Do we have input lengths?
            # Model inputs {"x": ...} didn't pass lengths explicitly to model forward?
            # PadCollate in loader puts "lengths" in batch.
            input_lengths = batch.get("lengths")
            if input_lengths is None:
                 # Infer from shape (B, T) -> assume full length if not provided
                 B, T, _ = logits.shape
                 input_lengths = torch.full((B,), T, dtype=torch.long, device=logits.device)
            
            # Target Lengths
            target_lengths = batch.get("target_lengths")
            if target_lengths is None:
                 # Infer (count non-zeros? or assume full)
                 # We populated it in PadCollate
                 B, S = targets.shape
                 target_lengths = torch.full((B,), S, dtype=torch.long, device=logits.device)
            
            loss = self.ctc_loss_fn(logits, targets, input_lengths, target_lengths)
            return {"loss": loss}

        else:
            # Fallback to CrossEntropy (Classification)
            if logits.dim() == 3:
                 B, T, V = logits.shape
                 # Flatten
                 logits = logits.reshape(B*T, V)
                 targets = targets.reshape(-1)
            
            loss = self.loss_fn(logits, targets)
            return {"loss": loss}
