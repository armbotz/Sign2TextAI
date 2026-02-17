import torch
import torch.nn as nn
from typing import List, Any, Dict, Optional
from src.model.builder import ModelBuilder
from src.data.tokenizer import TokenizerWrapper
from src.data.loader import collate_fn
import logging

logger = logging.getLogger(__name__)

class InferencePredictor:
    """
    A high-level interface for running inference.
    """
    def __init__(self, checkpoint_path: str, device: str = 'cpu'):
        self.device = torch.device(device)
        
        # 1. Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        config = checkpoint["config"]
        
        # 2. Re-instantiate Model
        builder = ModelBuilder()
        # Input shape from config or default
        input_shape = config["data"].get("input_shape", (1, 30, 86, 3))
        self.model = builder.build_model(config["model"], input_shape)
        
        # 3. Load state dict
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.to(self.device)
        self.model.eval()
        
        # 4. Setup Tokenizer
        tokenizer_name = config["data"].get("tokenizer_name", "hf-internal-testing/tiny-random-gpt2")
        self.tokenizer = TokenizerWrapper(tokenizer_name)
        
        logger.info(f"Predictor initialized from {checkpoint_path}")

    @torch.no_grad()
    def predict_batch(self, raw_inputs: List[Dict[str, Any]]) -> List[str]:
        """
        1. Preprocess batch (assume inputs already have 'keypoints')
        2. Collate and move to device.
        3. Forward.
        4. Decode.
        """
        if not raw_inputs:
            return []
            
        # 1. Preprocess & Collate
        # For inference, we use dummy tokens if not provided
        batch_items = []
        for item in raw_inputs:
            processed = self._preprocess_single(item)
            batch_items.append(processed)
            
        batch = collate_fn(batch_items)
        
        # 2. Forward
        kp = batch["keypoints"].to(self.device)
        preds = self.model(kp)
        
        # Global Pooling (matching Runner logic)
        if preds.dim() == 4:
            preds = torch.mean(preds, dim=[1, 2])
        elif preds.dim() == 3:
            preds = torch.mean(preds, dim=1)
            
        # 3. Decode
        token_ids = torch.argmax(preds, dim=-1).cpu().tolist()
        # In a real seq2seq, we'd have a decoding loop.
        # Here we just decode the single class prediction.
        
        results = [self._decode_tokens([tid]) for tid in token_ids]
        return results

    def _decode_tokens(self, token_ids: List[int]) -> str:
        """
        Convert token IDs back to string.
        """
        return self.tokenizer.tokenizer.decode(token_ids)

    def _preprocess_single(self, raw_input: Dict[str, Any]) -> Dict[str, Any]:
        """
        Ensures input has required fields for collate_fn.
        """
        kp = raw_input["keypoints"]
        if not isinstance(kp, torch.Tensor):
            kp = torch.tensor(kp).float()
            
        return {
            "keypoints": kp,
            "tokens": torch.tensor([]), # No targets during inference
            "text": ""
        }
