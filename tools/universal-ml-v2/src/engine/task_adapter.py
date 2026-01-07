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
        
        # Decoder Masking State
        self.decoder_mask_prob = 0.0
        
        # Decoder for Validation (Mock Identity for now)
        # In Incr 3 this will use the central Tokenizer
        self.inv_vocab = {i: chr(i) for i in range(128)} # Match IdentityTokenizer

    def decode(self, model_output: Dict[str, torch.Tensor], tokenizer=None) -> list[str]:
        """
        Decodes logits to strings.
        Supports CTC Greedy Decoding.
        """
        # MAE / Reconstruction: No decoding to text
        if self.config.get("type", "classification") in ["masked_reconstruction", "contrastive"]:
             # Return empty strings for the batch
             # Need batch size
             if isinstance(model_output, dict):
                 # Try to find a tensor to get batch size
                 keys = ["out", "video_features", "x_reconstructed"]
                 val = None
                 for k in keys:
                     if k in model_output:
                         val = model_output[k]
                         break
                 if val is None: val = next(iter(model_output.values()))
                 logits = val
             else:
                 logits = model_output
             return [""] * logits.shape[0]

        if isinstance(model_output, dict):
            logits = model_output.get("out")
        else:
            logits = model_output
        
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
        
        # SPECIAL: Autoregressive Decoder Input
        # If model expects 'tgt' (decoder input), we must shift targets right
        # and prepend SOS token (0? or from config?).
        # For now, we assume 0 is BLANK/PAD/SOS for simplicity in this increment.
        # But we need "tgt" in inputs if config says so.
        # Check if `tgt` is mapped or if task type implies it.
        task_type = self.config.get("type", "classification")
        if task_type == "sequence_translation":
            # Autoregressive: Input to decoder is targets shifted right
            # Target: [A, B, C, EOS]
            # Input:  [SOS, A, B, C]
            target_key = self.target_mapping.get("targets", "token_ids")
            if target_key in batch:
                targets = batch[target_key]
                # Shift
                # Assume 0 is SOS.
                sos_token = torch.zeros((targets.shape[0], 1), dtype=targets.dtype, device=targets.device)
                decoder_input = torch.cat([sos_token, targets[:, :-1]], dim=1)
                
                # Apply Decoder Input Masking (Scheduled)
                # We mask indices > 0 to preserve SOS (index 0). 
                # Wait, SOS is 0. If we mask with 0, it's fine.
                # But we typically want to mask *content*.
                if self.decoder_mask_prob > 0.0 and self.config.get("type") == "sequence_translation":
                    # Create mask: True = Masked
                    # Don't mask SOS (first token)
                    B, T = decoder_input.shape
                    
                    # Generate random float matrix
                    rand_matrix = torch.rand((B, T), device=decoder_input.device)
                    
                    # Create mask. 
                    # 1. Mask where rand < prob
                    mask = rand_matrix < self.decoder_mask_prob
                    
                    # 2. Force first token (SOS) to NOT be masked? 
                    # Actually SOS is 0. If we replace with 0, no change.
                    # But real tokens are >0.
                    # Let's ensure we don't mask Padding either (though padding is 0).
                    # So: Mask where (rand < prob) AND (decoder_input != 0)
                    mask = mask & (decoder_input != 0)
                    
                    # Apply mask (Set to 0)
                    decoder_input = decoder_input.masked_fill(mask, 0)
                    
                    # Debug print occasionally? No, heavy.
                
                inputs["tgt"] = decoder_input

        # SPECIAL: Contrastive Learning (SignCLIP)
        if task_type == "contrastive":
             # Looking for 'text' input. 
             # If mapping explictly set:
             if "text" in self.input_mapping and self.input_mapping["text"] in batch:
                  inputs["text"] = batch[self.input_mapping["text"]]
             # Fallback if no mapping or mapping failed but token_ids exists
             elif "token_ids" in batch:
                  inputs["text"] = batch["token_ids"]
             
             if "text" not in inputs:
                  raise ValueError(f"Contrastive Task requires 'text' input. Batch Keys: {list(batch.keys())}")
                
        return inputs

    def compute_loss(self, model_output: Dict[str, torch.Tensor], batch: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        """
        Computes loss.
        """
        # 1. Get Logits
        if isinstance(model_output, dict):
            logits = model_output.get("out")
        else:
            logits = model_output
        
        # 2. Get Targets
        # Map generic 'targets' key to whatever is in the batch (e.g. 'token_ids')
        target_key = self.target_mapping.get("targets", "token_ids")
        if target_key not in batch:
            raise ValueError(f"Target key '{target_key}' not found in batch. Available: {batch.keys()}")
            
        targets = batch[target_key]
        
        # 3. Compute Loss
        task_type = self.config.get("type", "classification")
        
        if task_type == "ctc":
            # Use CTC Loss
            # Logits: (B, T, V) -> (T, B, V) for CTC
            if not hasattr(self, "ctc_loss_fn"):
                self.ctc_loss_fn = nn.CTCLoss(blank=0, zero_infinity=True)
                
            logits = model_output.get("out")
            logits = logits.permute(1, 0, 2) # (T, B, V)
            logits = nn.functional.log_softmax(logits, dim=2)
            
            # Input Lengths (Features)
            input_lengths = batch.get("lengths")
            if input_lengths is None:
                 B, T, _ = logits.shape
                 input_lengths = torch.full((B,), T, dtype=torch.long, device=logits.device)
            
            # Target Lengths
            target_lengths = batch.get("target_lengths")
            if target_lengths is None:
                 B, S = targets.shape
                 target_lengths = torch.full((B,), S, dtype=torch.long, device=logits.device)
            
            loss = self.ctc_loss_fn(logits, targets, input_lengths, target_lengths)
            return {"loss": loss}

        elif task_type == "sequence_translation":
            # Cross Entropy on (B, T, V) vs (B, T)
            # targets should be "token_ids" (indices)
            
            # Logits: (B, T, V)
            # Targets: (B, T)
            if logits.dim() == 3:
                B, T, V = logits.shape
                logits_flat = logits.reshape(-1, V)
                targets_flat = targets.reshape(-1)
                
                loss = self.loss_fn(logits_flat, targets_flat)
                return {"loss": loss}
            else:
                raise ValueError(f"Sequence Translation expects 3D logits, got {logits.shape}")

        elif task_type == "masked_reconstruction":
            # MSE Loss on (B, T, C) vs (B, T, C)
            # Logits: (B, T, C)
            # Targets: (B, T, C) - Should be Clean Scaled Keypoints
            
            if not hasattr(self, "mse_loss"):
                self.mse_loss = nn.MSELoss()
                
            loss = self.mse_loss(logits, targets)
            return {"loss": loss}

        elif task_type == "contrastive":
            # InfoNCE Loss (Symmetric)
            # Model Output: {video_features, text_features, logit_scale}
            video_features = model_output["video_features"]
            text_features = model_output["text_features"]
            logit_scale = model_output["logit_scale"]
            
            # Normalize (Safety)
            # F is torch.nn.functional imported as F (Line 3? Check imports)
            import torch.nn.functional as F
            video_features = F.normalize(video_features, p=2, dim=1)
            text_features = F.normalize(text_features, p=2, dim=1)
            
            # Cosine Sim
            logits_per_video = logit_scale * video_features @ text_features.t()
            logits_per_text = logits_per_video.t()
            
            batch_size = video_features.shape[0]
            ground_truth = torch.arange(batch_size, dtype=torch.long, device=video_features.device)
            
            loss_v = self.loss_fn(logits_per_video, ground_truth)
            loss_t = self.loss_fn(logits_per_text, ground_truth)
            
            total_loss = (loss_v + loss_t) / 2
            return {"loss": total_loss, "logit_scale": logit_scale.mean()}

        else:
            # Fallback to standard CE
            if logits.dim() == 3:
                 B, T, V = logits.shape
                 logits = logits.reshape(B*T, V)
                 targets = targets.reshape(-1)
            
            loss = self.loss_fn(logits, targets)
            return {"loss": loss}
