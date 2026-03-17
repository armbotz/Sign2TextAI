import torch
import pyarrow as pa
import numpy as np
from transformers import AutoTokenizer
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

from src.core.config import DataConfig
from .base import AbstractDataAdapter
from ..augmentation.geometric import RandomRotate, RandomScale
from ..augmentation.signal import RandomTimeMask

class RuntimeAdapter(AbstractDataAdapter):
    def __init__(self, config: DataConfig, split: str = "train"):
        super().__init__(config, split)
        
        # 1. Select Path
        if split == "train":
            path_str = config.train_arrow_path
        else:
            path_str = config.val_arrow_path
        
        if not path_str:
            # Fallback or error? For now, raise if missing for requested split
            raise ValueError(f"No Arrow path provided for split '{split}' in config.")
            
        self.arrow_path = Path(path_str)
        if not self.arrow_path.exists():
            raise FileNotFoundError(f"Arrow file not found: {self.arrow_path}")
            
        # 2. Delayed Loading (for Multiprocessing Pickling)
        # We process metadata on init (main process), but close file handles.
        # Workers re-open in __getitem__.
        self.table = None # Placeholder
        self._load_indices() # Load validation indices temporarily
        
        # 3. Tokenizer
        self.tokenizer = None
        if config.pretrained_tokenizer_model:
            self.tokenizer = AutoTokenizer.from_pretrained(
                config.pretrained_tokenizer_model,
                trust_remote_code=True
            )
            # Ensure padding token exists
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # 4. Augmentations
        self.use_aug = (split == 'train' and config.augmentation.enabled)
        if self.use_aug:
            self.aug_rotate = RandomRotate(config.augmentation.rotate_deg)
            self.aug_scale = RandomScale(config.augmentation.scale_noise)
            self.aug_mask = RandomTimeMask(config.augmentation.time_mask_prob)

    def _load_indices(self):
        """
        Opens file briefly to check size/split.
        This is called once in main process.
        """
        source = pa.memory_map(str(self.arrow_path), 'r')
        table = pa.ipc.open_file(source).read_all()
        
        # Filter Indices by Split (if mixed file) OR assume all if separate files
        # Since we switched to separate files:
        # Check if 'split' column exists and filter just in case logic mixed them up
        if "split" in table.column_names:
            split_col = table["split"]
            all_splits = split_col.to_numpy().astype(str)
            self.indices = np.where(all_splits == self.split)[0]
            if len(self.indices) == 0 and len(table) > 0:
                print(f"Warning: No samples found for split='{self.split}' in {self.arrow_path}. Using all.")
                self.indices = np.arange(len(table))
        else:
            self.indices = np.arange(len(table))
            
        print(f"RuntimeAdapter ({self.split}): {len(self.indices)} samples.")
        # Close to allow pickling
        del table
        source.close()
        
    def _ensure_loaded(self):
        """Lazy load in worker process."""
        if self.table is None:
            self.source = pa.memory_map(str(self.arrow_path), 'r')
            self.table = pa.ipc.open_file(self.source).read_all()
            self.features_col = self.table["features"]
            self.text_col = self.table["text"]

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        self._ensure_loaded()
        real_idx = self.indices[idx]
        
        # 1. Load Features
        raw_list = self.features_col[real_idx].as_py() 
        features = torch.tensor(raw_list, dtype=torch.float32)
        
        # 2. Augmentation
        if self.use_aug:
            # Reshape (Time, Nodes, 3) for geometric ops
            # Input dim 258 -> 86 * 3
            T, D = features.shape
            num_nodes = D // 3
            
            features_3d = features.view(T, num_nodes, 3)
            
            # Apply Gemoetric
            features_3d = self.aug_rotate(features_3d)
            features_3d = self.aug_scale(features_3d)
            
            # Flatten back
            features = features_3d.view(T, D)
            
            # Apply Signal
            features = self.aug_mask(features)
            
        # 3. Tokenize Text
        text = self.text_col[real_idx].as_py()
        token_ids = torch.empty(0)
        
        if self.tokenizer:
            # Return token ids (no padding here, handled in collate)
            encoded = self.tokenizer(text, return_tensors='pt', add_special_tokens=True)
            token_ids = encoded.input_ids.squeeze(0) # (Seq,)

        return {
            "features": features,
            "text": text,
            "token_ids": token_ids,
            "index": idx
        }

    @property
    def input_shape(self) -> Tuple[int, ...]:
        # Peek at input shape via temporary load
        if self.table is None:
             self._ensure_loaded()
             
        if len(self.indices) > 0:
            first = self.features_col[self.indices[0]].as_py()
            if first and len(first) > 0:
                return (len(first[0]),)
        return (258,) # Default fallback
    
    @property
    def target_vocab_size(self) -> int:
        if self.tokenizer:
            return self.tokenizer.vocab_size
        return 0
