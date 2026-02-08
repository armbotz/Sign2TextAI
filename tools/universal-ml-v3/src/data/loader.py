import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader
from functools import partial
from typing import List, Dict, Any

from .adapters.base import AbstractDataAdapter

def collate_fn_base(batch: List[Dict[str, Any]], pad_token_id: int = 0) -> Dict[str, Any]:
    """
    Collate function for padding features and tokens.
    """
    # Filter out None if any
    batch = [b for b in batch if b is not None]
    if len(batch) == 0:
        return {}

    features = [b['features'] for b in batch]
    token_ids = [b['token_ids'] for b in batch]
    texts = [b['text'] for b in batch]
    indices = [b['index'] for b in batch]
    
    # 1. Pad Features (N, Time, D)
    # padding_value=0.0 is standard for zero-padding signal
    features_padded = pad_sequence(features, batch_first=True, padding_value=0.0)
    feature_lengths = torch.tensor([f.shape[0] for f in features], dtype=torch.long)
    
    # 2. Pad Tokens (N, SeqLen)
    tokens_padded = pad_sequence(token_ids, batch_first=True, padding_value=pad_token_id)
    token_lengths = torch.tensor([t.shape[0] for t in token_ids], dtype=torch.long)
    
    # 3. Create Attention Masks (Optional, but often needed)
    # Mask is 1 for valid, 0 for pad usually
    # Can govern this via lengths downstream. 
    
    return {
        "features": features_padded,      # (N, T, D)
        "feature_lengths": feature_lengths, # (N,)
        "token_ids": tokens_padded,       # (N, L)
        "token_lengths": token_lengths,   # (N,)
        "texts": texts,
        "indices": torch.tensor(indices, dtype=torch.long)
    }

def make_dataloader(adapter: AbstractDataAdapter, config, shuffle: bool = True) -> DataLoader:
    """
    Factory to create High-Performance DataLoader.
    """
    # Determine Padding Token ID
    pad_id = 0
    if hasattr(adapter, 'tokenizer') and adapter.tokenizer:
        if adapter.tokenizer.pad_token_id is not None:
            pad_id = adapter.tokenizer.pad_token_id
            
    # Bind pad_id to collate
    collate = partial(collate_fn_base, pad_token_id=pad_id)
    
    loader = DataLoader(
        adapter,
        batch_size=config.training.batch_size,
        shuffle=shuffle, # Usually True for Train, False for Val
        num_workers=config.data.num_workers,
        collate_fn=collate,
        pin_memory=True,
        drop_last=True if shuffle else False, # Drop last incomplete batch during training
        persistent_workers=(config.data.num_workers > 0),
        prefetch_factor=config.data.prefetch_factor if config.data.num_workers > 0 else None
    )
    
    return loader
