import torch
from torch.utils.data import IterableDataset, DataLoader
import pyarrow.parquet as pq
import numpy as np
from pathlib import Path
from typing import List, Iterator, Tuple, Dict
import glob
import random

class ASLDataset(IterableDataset):
    def __init__(self, shards: List[Path], config: Dict):
        self.shards = shards
        self.config = config
        self.columns = ['keypoints', 'length', 'sentence']
        
    def __iter__(self) -> Iterator[Dict[str, torch.Tensor]]:
        worker_info = torch.utils.data.get_worker_info()
        
        # Shuffle shards at the start of each epoch (if training)
        # For validation, we might want deterministic order, but shuffling shards is generally fine.
        shards_to_read = self.shards.copy()
        random.shuffle(shards_to_read)
        
        # Split workload among workers
        if worker_info is not None:
            # Per-worker shard assignment
            per_worker = int(np.ceil(len(shards_to_read) / float(worker_info.num_workers)))
            worker_id = worker_info.id
            iter_start = worker_id * per_worker
            iter_end = min(iter_start + per_worker, len(shards_to_read))
            shards_to_read = shards_to_read[iter_start:iter_end]
            
        for shard_path in shards_to_read:
            try:
                # Read entire shard into memory
                table = pq.read_table(shard_path, columns=self.columns)
                
                # OPTIMIZATION: Vectorized extraction
                # Instead of iterating rows and converting to python list -> numpy (slow),
                # we extract the underlying flat array and offsets.
                
                # 1. Keypoints
                kp_col = table['keypoints'].combine_chunks()
                kp_values = kp_col.values.to_numpy() # The giant 1D float array
                kp_offsets = kp_col.offsets.to_numpy() # The start/end indices
                
                # 2. Lengths & Sentences
                # These are small, so .to_pylist() is fine, or to_numpy()
                length_list = table['length'].to_numpy()
                sentence_list = table['sentence'].to_pylist()
                
                num_rows = table.num_rows
                indices = list(range(num_rows))
                random.shuffle(indices)
                
                for i in indices:
                    T = length_list[i]
                    if T == 0:
                        continue
                        
                    # Fast slice from the giant array
                    start = kp_offsets[i]
                    end = kp_offsets[i+1]
                    kps_flat = kp_values[start:end]
                    
                    # Reshape (Zero-copy view if possible)
                    kps = kps_flat.reshape(T, 1629)
                    
                    # Extract text
                    text = sentence_list[i]
                    
                    yield {
                        "keypoints": torch.from_numpy(kps.copy()), # Make writable
                        "text": text,
                        "length": torch.tensor(T, dtype=torch.long)
                    }
                    
            except Exception as e:
                print(f"Error reading shard {shard_path}: {e}")
                continue

def collate_fn(batch: List[Dict]) -> Dict[str, torch.Tensor]:
    """
    Custom collate function to pad sequences to the longest in the batch.
    """
    # Sort by length (descending) for packing (optional but good practice for RNNs)
    batch.sort(key=lambda x: x['length'], reverse=True)
    
    lengths = torch.tensor([x['length'] for x in batch], dtype=torch.long)
    max_len = lengths[0]
    
    # Pad keypoints
    # Output shape: (Batch, MaxTime, Features)
    batch_size = len(batch)
    features_dim = batch[0]['keypoints'].shape[1]
    
    padded_kps = torch.zeros(batch_size, max_len, features_dim, dtype=torch.float32)
    
    texts = []
    
    for i, item in enumerate(batch):
        kps = item['keypoints']
        len_i = item['length']
        padded_kps[i, :len_i, :] = kps
        texts.append(item['text'])
        
    return {
        "keypoints": padded_kps,
        "lengths": lengths,
        "texts": texts
    }

def get_dataloaders(config: Dict):
    """
    Creates Train and Val DataLoaders.
    Splits shards: Last 4 shards -> Val, Rest -> Train.
    """
    data_root = Path(config['data_root'])
    split = config['split']
    processed_dir = data_root / "processed_data"
    
    # Find all shards
    all_shards = sorted(list(processed_dir.glob(f"{split}_data_*.parquet")))
    
    if not all_shards:
        raise FileNotFoundError(f"No shards found in {processed_dir}")
        
    # Split strategy: Reserve last 4 for validation
    val_shard_count = 4
    if len(all_shards) <= val_shard_count:
        print("Warning: Not enough shards for split. Using last 1 for validation.")
        val_shard_count = 1
        
    train_shards = all_shards[:-val_shard_count]
    val_shards = all_shards[-val_shard_count:]
    
    print(f"Total Shards: {len(all_shards)}")
    print(f"Train Shards: {len(train_shards)}")
    print(f"Val Shards:   {len(val_shards)}")
    
    train_ds = ASLDataset(train_shards, config)
    val_ds = ASLDataset(val_shards, config)
    
    train_loader = DataLoader(
        train_ds, 
        batch_size=config['training']['batch_size'], 
        num_workers=config['training']['num_workers'],
        collate_fn=collate_fn,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_ds, 
        batch_size=config['training']['batch_size'], 
        num_workers=config['training']['num_workers'],
        collate_fn=collate_fn,
        pin_memory=True
    )
    
    return train_loader, val_loader
