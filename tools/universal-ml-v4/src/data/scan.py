import os
import json
import torch
from typing import Dict, Any, List, Optional
from src.data.blocks.sources import Block
from src.data.scaler import WelfordScaler
from src.data.tokenizer import TokenizerWrapper
from src.core.io import ensure_dir
import logging

logger = logging.getLogger(__name__)

class DatasetScanJob:
    """
    A standalone process that iterates over the dataset to compute 
    global statistics (Mean/Std) and train/prepare the Tokenizer.
    """
    def __init__(self, source_block: Block, config: Dict[str, Any]):
        """
        Config: `output_dir`, `feature_dim`.
        """
        self.source_block = source_block
        self.output_dir = config.get("output_dir", "data/processed")
        self.feature_dim = config.get("feature_dim", 3)
        
        self.scaler = WelfordScaler(self.feature_dim)
        
        # Tokenizer initialization is optional — only needed for seq2seq tasks.
        # For classification, we only need scaler stats.
        self.tokenizer_name = config.get("tokenizer_name", None)
        if self.tokenizer_name:
            self.tokenizer = TokenizerWrapper(self.tokenizer_name)
        else:
            self.tokenizer = None

    def run(self):
        """
        1. Iterate ALL items in source.
        2. Update Scaler with keypoints.
        3. (Optional) Train/Verify Tokenizer.
        4. Save stats.json and vocab files.
        """
        ensure_dir(self.output_dir)
        
        logger.info(f"Starting dataset scan. Total items: {len(self.source_block)}")
        
        for i, item in enumerate(self.source_block.process()):
            # Update Scaler
            kp = item.get("keypoints")
            if kp is not None:
                if not isinstance(kp, torch.Tensor):
                    kp = torch.tensor(kp)
                self.scaler.partial_fit(kp)
            
            if (i + 1) % 1000 == 0:
                logger.info(f"Scanned {i+1} items...")

        # Save Scaler Stats
        stats = self.scaler.get_state()
        # Convert tensors to lists for JSON
        serializable_stats = {
            "mean": stats["mean"].tolist(),
            "m2": stats["m2"].tolist(),
            "count": stats["count"],
            "std": torch.sqrt(stats["m2"] / stats["count"]).tolist() if stats["count"] > 0 else []
        }
        
        stats_path = os.path.join(self.output_dir, "stats.json")
        with open(stats_path, "w") as f:
            json.dump(serializable_stats, f, indent=2)
        logger.info(f"Saved stats to {stats_path}")

        # Save Tokenizer (only if initialized)
        if self.tokenizer:
            tokenizer_path = os.path.join(self.output_dir, "tokenizer")
            ensure_dir(tokenizer_path)
            self.tokenizer.save_pretrained(tokenizer_path)
            logger.info(f"Saved tokenizer to {tokenizer_path}")

        return serializable_stats
