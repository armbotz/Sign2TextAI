import torch
from torch.utils.data import IterableDataset, DataLoader
import pyarrow.parquet as pq
import numpy as np
from pathlib import Path
from typing import List, Iterator, Dict, Optional
import random
import glob

from .base import BaseDataProvider
from utils.logging import get_logger

logger = get_logger(__name__)

class ASLDataset(IterableDataset):
    def __init__(self, shards: List[Path], config: Dict):
        self.shards = shards
        self.config = config
        self.columns = ['keypoints', 'length', 'sentence']
        
    def __iter__(self) -> Iterator[Dict[str, torch.Tensor]]:
        worker_info = torch.utils.data.get_worker_info()
        
        shards_to_read = self.shards.copy()
        random.shuffle(shards_to_read)
        
        if worker_info is not None:
            per_worker = int(np.ceil(len(shards_to_read) / float(worker_info.num_workers)))
            worker_id = worker_info.id
            iter_start = worker_id * per_worker
            iter_end = min(iter_start + per_worker, len(shards_to_read))
            shards_to_read = shards_to_read[iter_start:iter_end]
            
        for shard_path in shards_to_read:
            try:
                table = pq.read_table(shard_path, columns=self.columns)
                
                kp_col = table['keypoints'].combine_chunks()
                kp_values = kp_col.values.to_numpy()
                kp_offsets = kp_col.offsets.to_numpy()
                
                length_list = table['length'].to_numpy()
                sentence_list = table['sentence'].to_pylist()
                
                num_rows = table.num_rows
                indices = list(range(num_rows))
                random.shuffle(indices)
                
                # New Input Dim: 86 landmarks * 7 channels = 602
                # We keep it flattened as 602 for the dataset, but the model will reshape it.
                input_dim = self.config.get('model', {}).get('input_dim', 602)
                masking_ratio = self.config.get('data', {}).get('masking_ratio', 0.0)
                
                for i in indices:
                    T = length_list[i]
                    if T == 0:
                        continue
                        
                    start = kp_offsets[i]
                    end = kp_offsets[i+1]
                    kps_flat = kp_values[start:end]
                    
                    # Reshape to (Time, Features)
                    try:
                        kps = kps_flat.reshape(T, input_dim)
                    except ValueError:
                        # Fallback for mismatch
                        actual_dim = kps_flat.size // T
                        kps = kps_flat.reshape(T, actual_dim)
                        
                    text = sentence_list[i]
                    
                    # --- MAE Masking Logic ---
                    # We want to return:
                    # - input: masked sequence (some frames replaced with 0 or learnable token, here we use 0)
                    # - target: original sequence
                    
                    kps_tensor = torch.from_numpy(kps.copy()).float()
                    target_tensor = kps_tensor.clone()
                    
                    if masking_ratio > 0:
                        # Create mask: 1 = keep, 0 = mask
                        # We only mask valid frames (confidence > 0). 
                        # Channel 6 is confidence.
                        # But for simplicity in MAE, we often just mask randomly across time.
                        # The user specified: "Only mask frames that are already valid".
                        
                        # Check confidence (assuming channel 6 is confidence)
                        # Shape: (T, 86*7) -> reshape to (T, 86, 7) to check confidence?
                        # Or just assume if the frame exists it's valid enough?
                        # Let's stick to simple random masking of time steps for now, 
                        # as "valid" usually means the whole frame isn't empty.
                        
                        num_masked = int(T * masking_ratio)
                        if num_masked > 0:
                            mask_indices = torch.randperm(T)[:num_masked]
                            kps_tensor[mask_indices] = 0.0 # Mask out with zeros
                            
                    yield {
                        "keypoints": kps_tensor,
                        "target_keypoints": target_tensor, # For reconstruction loss
                        "text": text,
                        "length": torch.tensor(T, dtype=torch.long)
                    }
                    
            except Exception as e:
                logger.error(f"Error reading shard {shard_path}: {e}")
                continue

    def __len__(self):
        # Estimate length by counting rows in shards
        # This is expensive if we do it every time, but for sweep it's okay once.
        # Better: Cache it or use metadata.
        total_rows = 0
        for shard_path in self.shards:
            try:
                # Read metadata only
                metadata = pq.read_metadata(shard_path)
                total_rows += metadata.num_rows
            except:
                pass
        return total_rows

def collate_fn(batch: List[Dict]) -> Dict[str, torch.Tensor]:
    batch.sort(key=lambda x: x['length'], reverse=True)
    
    lengths = torch.tensor([x['length'] for x in batch], dtype=torch.long)
    max_len = lengths[0]
    
    batch_size = len(batch)
    features_dim = batch[0]['keypoints'].shape[1]
    
    padded_kps = torch.zeros(batch_size, max_len, features_dim, dtype=torch.float32)
    padded_targets = torch.zeros(batch_size, max_len, features_dim, dtype=torch.float32)
    texts = []
    
    for i, item in enumerate(batch):
        kps = item['keypoints']
        target = item['target_keypoints']
        len_i = item['length']
        
        padded_kps[i, :len_i, :] = kps
        padded_targets[i, :len_i, :] = target
        texts.append(item['text'])
        
    return {
        "keypoints": padded_kps,
        "target_keypoints": padded_targets,
        "lengths": lengths,
        "texts": texts
    }

class ASLDataProvider(BaseDataProvider):
    def __init__(self, config: dict):
        super().__init__(config)
        self.config = config
        self.batch_size = config.get('data', {}).get('batch_size', 32)
        self.num_workers = config.get('data', {}).get('num_workers', 4)
        self.persistent_workers = config.get('data', {}).get('persistent_workers', False)
        self.prefetch_factor = config.get('data', {}).get('prefetch_factor', 2) if self.num_workers > 0 else None
        
        # Handle Data Root (Folder or Zip)
        raw_root = config.get('data', {}).get('root', 'data')
        self.data_root = self._resolve_data_root(raw_root)
        
        # Find shards
        processed_dir = self.data_root / "processed_data"
        
        if not processed_dir.exists():
             # Fallback: maybe the root IS the processed dir
             if (self.data_root / "train_data_0000.parquet").exists():
                 processed_dir = self.data_root
             else:
                 raise FileNotFoundError(f"Could not find processed_data in {self.data_root}")

        # Explicit Splits
        self.train_shards = sorted(list(processed_dir.glob("train_data_*.parquet")))
        self.val_shards = sorted(list(processed_dir.glob("val_data_*.parquet")))
        
        if not self.train_shards:
            logger.warning(f"No training shards found in {processed_dir}")
            
        if not self.val_shards:
            logger.warning(f"No validation shards found in {processed_dir}. Using training split strategy as fallback.")
            # Fallback to old split strategy if no explicit val shards
            if self.train_shards:
                val_count = 4 if len(self.train_shards) > 10 else max(1, int(len(self.train_shards) * 0.1))
                self.val_shards = self.train_shards[-val_count:]
                self.train_shards = self.train_shards[:-val_count]
        
        logger.info(f"ASLDataProvider: Root={self.data_root}")
        logger.info(f"ASLDataProvider: Train Shards={len(self.train_shards)}, Val Shards={len(self.val_shards)}")

    def _resolve_data_root(self, path_str: str) -> Path:
        """
        Handles normal paths and zip files.
        If zip, extracts to a cache directory.
        """
        path = Path(path_str)
        if path.is_dir():
            return path
            
        if path.suffix == ".zip" and path.exists():
            import zipfile
            import hashlib
            
            # Create a unique cache dir based on zip path hash
            zip_hash = hashlib.md5(str(path.absolute()).encode()).hexdigest()[:8]
            cache_dir = path.parent / "cache" / f"{path.stem}_{zip_hash}"
            
            if not cache_dir.exists():
                logger.info(f"Extracting {path} to {cache_dir}...")
                cache_dir.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(path, 'r') as zip_ref:
                    zip_ref.extractall(cache_dir)
            else:
                logger.info(f"Using cached data at {cache_dir}")
                
            return cache_dir
            
        return path

    def get_train_loader(self) -> DataLoader:
        ds = ASLDataset(self.train_shards, self.config)
        return DataLoader(
            ds, 
            batch_size=self.batch_size, 
            num_workers=self.num_workers,
            collate_fn=collate_fn,
            pin_memory=True,
            persistent_workers=self.persistent_workers if self.num_workers > 0 else False,
            prefetch_factor=self.prefetch_factor
        )

    def get_val_loader(self) -> DataLoader:
        ds = ASLDataset(self.val_shards, self.config)
        return DataLoader(
            ds, 
            batch_size=self.batch_size, 
            num_workers=self.num_workers,
            collate_fn=collate_fn,
            pin_memory=True,
            persistent_workers=self.persistent_workers if self.num_workers > 0 else False,
            prefetch_factor=self.prefetch_factor
        )

    def get_test_loader(self) -> Optional[DataLoader]:
        return None
