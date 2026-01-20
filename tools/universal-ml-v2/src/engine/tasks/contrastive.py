import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any

class ContrastiveTask:
    """
    Task Adapter for Contrastive Learning (SignCLIP).
    Computes InfoNCE Loss between two modalities.
    """
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.input_mapping = config.get("input_mapping", {})
        # Temperature is usually a learnable parameter inside the MODEL, not the task.
        # But if the model returns normalized embeddings, the task can handle the loss logic.
        # However, typical CLIP implementations have the temperature as a model parameter.
        # We will assume the model outputs (video_embeds, text_embeds, logit_scale).
        # OR the model just outputs embeddings and we accept raw logits.
        
        # Standard CLIP: Model outputs (image_features, text_features, logit_scale)
        self.loss_fn = nn.CrossEntropyLoss()
        
    def batch_to_model_inputs(self, batch: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        inputs = {}
        import sys
        print(f"DEBUG: ContrastiveTask batch keys: {list(batch.keys())}")
        sys.stdout.flush()
        
        # Video Input
        if "x" in self.input_mapping:
            inputs["x"] = batch[self.input_mapping["x"]]
        elif "keypoints" in batch:
            inputs["x"] = batch["keypoints"]
            
        # Text Input
        if "text" in self.input_mapping:
            inputs["text"] = batch[self.input_mapping["text"]]
        elif "token_ids" in batch:
            inputs["text"] = batch["token_ids"]
        
        if "text" not in inputs:
             raise ValueError("ContrastiveTask: 'text' input missing. Batch keys: " + str(list(batch.keys())))
            
        return inputs

    def compute_loss(self, model_output: Dict[str, torch.Tensor], batch: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        """
        Computes symmetric InfoNCE loss.
        Expects model_output to contain:
        - "video_features": (B, D)
        - "text_features": (B, D)
        - "logit_scale": scalar or (1,)
        """
        video_features = model_output["video_features"]
        text_features = model_output["text_features"]
        logit_scale = model_output["logit_scale"]
        
        # Ensure normalization (should be done in model, but safety check)
        video_features = F.normalize(video_features, p=2, dim=1)
        text_features = F.normalize(text_features, p=2, dim=1)
        
        # Cosine similarity as logits
        # (B, D) @ (D, B) -> (B, B)
        logits_per_video = logit_scale * video_features @ text_features.t()
        logits_per_text = logits_per_video.t()
        
        batch_size = video_features.shape[0]
        ground_truth = torch.arange(batch_size, dtype=torch.long, device=video_features.device)
        
        # Symmetric Loss
        loss_v = self.loss_fn(logits_per_video, ground_truth)
        loss_t = self.loss_fn(logits_per_text, ground_truth)
        
        total_loss = (loss_v + loss_t) / 2
        
        return {"loss": total_loss}

    def decode(self, model_output, tokenizer=None):
        # Contrastive task doesn't generate text
        return [""] * (model_output["video_features"].shape[0] if isinstance(model_output, dict) else 1)
