import torch
from torch.utils.data import Sampler
from typing import List, Dict, Any, Tuple, Iterator, Union
import random

def collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
    """
    Pad sequences to max length in batch. Stack tensors.
    Expected batch item keys: 'keypoints', 'tokens'
    """
    if not batch:
        return {}

    # 1. Collate Keypoints (Time, Nodes, Channels)
    # Different samples might have different Time dimensions
    kp_list = [item["keypoints"] for item in batch]
    max_kp_time = max(kp.shape[0] for kp in kp_list)
    nodes = kp_list[0].shape[1]
    channels = kp_list[0].shape[2]
    
    padded_kp = torch.zeros(len(batch), max_kp_time, nodes, channels)
    kp_mask = torch.zeros(len(batch), max_kp_time, dtype=torch.bool)
    
    for i, kp in enumerate(kp_list):
        t = kp.shape[0]
        padded_kp[i, :t, :, :] = kp
        kp_mask[i, :t] = True

    # 2. Collate Tokens (SequenceLength)
    tokens_list = [item["tokens"] for item in batch]
    if any(t.numel() > 0 for t in tokens_list):
        max_token_len = max(t.shape[0] for t in tokens_list)
        padded_tokens = torch.zeros(len(batch), max_token_len, dtype=torch.long)
        token_mask = torch.zeros(len(batch), max_token_len, dtype=torch.bool)
        
        for i, tokens in enumerate(tokens_list):
            l = tokens.shape[0]
            padded_tokens[i, :l] = tokens
            token_mask[i, :l] = True
    else:
        padded_tokens = torch.tensor([])
        token_mask = torch.tensor([])

    # 3. Collate class_id for classification
    class_ids = torch.stack([item["class_id"] for item in batch]) if "class_id" in batch[0] else torch.tensor([])

    # 4. Metadata
    metadata = [item.get("metadata", {}) for item in batch]
    # Add text for reference
    texts = [item.get("text", "") for item in batch]

    return {
        "keypoints": padded_kp,
        "kp_mask": kp_mask,
        "tokens": padded_tokens,
        "token_mask": token_mask,
        "class_id": class_ids,
        "text": texts,
        "metadata": metadata
    }

class StitchingSampler(Sampler):
    """
    Yields indices. If stitching, yield tuple (i, j). 
    Handle odd lengths by dropping last or using single.
    """
    def __init__(self, dataset_len: int, stitch_prob: float = 0.0, shuffle: bool = True):
        self.dataset_len = dataset_len
        self.stitch_prob = stitch_prob
        self.shuffle = shuffle

    def __iter__(self) -> Iterator[Union[int, Tuple[int, int]]]:
        indices = list(range(self.dataset_len))
        if self.shuffle:
            random.shuffle(indices)
            
        i = 0
        while i < len(indices):
            # Decide whether to stitch
            if random.random() < self.stitch_prob and i + 1 < len(indices):
                yield (indices[i], indices[i+1])
                i += 2
            else:
                yield indices[i]
                i += 1

    def __len__(self) -> int:
        return self.dataset_len
