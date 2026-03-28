import torch
import torch.nn as nn
from torch.utils.data import Sampler
from typing import List, Dict, Any, Tuple, Iterator, Union
import random
import numpy as np
import os
from multiprocessing import current_process

def seed_worker(worker_id):
    """
    Initialize DataLoader worker:
    1. Set unique random seeds (prevents identical augmentations across workers)
    2. BLACKLIST GPU: Force CUDA_VISIBLE_DEVICES to empty to prevent VRAM jump on Windows.
    """
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)
    
    # SABOTAGE CUDA: The only way to stop the "10GB Jump" on Windows spawn
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["CUDA_LAUNCH_BLOCKING"] = "0"

class SequenceCollator:
    """
    Pad sequences to max length in batch. Stack tensors.
    Uses efficient padding for variable-length keypoint sequences.
    """
    def __init__(self, blank_index: int = 18244):
        self.blank_index = blank_index

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        if not batch:
            return {}

        # 1. Collate Keypoints (Time, Nodes, Channels)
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

        # 2 & 3. Route Tokens and Class IDs based on dimensionality
        first_cid = batch[0].get("class_id", None)
        native_seq2seq = first_cid is not None and getattr(first_cid, "dim", lambda: 0)() >= 1
        
        if native_seq2seq:
            # We injected sequences directly into class_id via ASLProcessor
            tokens_list = [item["class_id"] for item in batch]
            class_ids = torch.tensor([]) # Clear scalars for seq2seq mode
            has_tokens = True
        else:
            # Standard classification, or traditional Tokenizer sequence
            class_ids = torch.stack([item["class_id"] for item in batch]) if first_cid is not None else torch.tensor([])
            tokens_list = [item.get("tokens", torch.tensor([], dtype=torch.long)) for item in batch]
            has_tokens = any(t.numel() > 0 for t in tokens_list)

        # sequence metrics to safely strip padding natively without masking target 0.
        _BLANK_PAD = self.blank_index
        if has_tokens:
            max_token_len = max(t.shape[0] for t in tokens_list)
            padded_tokens = torch.full((len(batch), max_token_len), _BLANK_PAD, dtype=torch.long)
            token_mask = torch.zeros(len(batch), max_token_len, dtype=torch.bool)
            
            for i, tokens in enumerate(tokens_list):
                l = tokens.shape[0]
                padded_tokens[i, :l] = tokens
                token_mask[i, :l] = True
        else:
            padded_tokens = torch.tensor([], dtype=torch.long)
            token_mask = torch.tensor([], dtype=torch.bool)
            
        # Sequence Length Trackers for CTC Loss
        input_lengths = torch.tensor([kp.shape[0] for kp in kp_list], dtype=torch.long)
        target_lengths = torch.tensor([t.shape[0] for t in tokens_list], dtype=torch.long) if has_tokens else torch.tensor([], dtype=torch.long)

        # 4. Metadata
        metadata = [item.get("metadata", {}) for item in batch]
        texts = [item.get("text", "") for item in batch]

        return {
            "keypoints": padded_kp,
            "kp_mask": kp_mask,
            "input_lengths": input_lengths,
            "tokens": padded_tokens,
            "token_mask": token_mask,
            "target_lengths": target_lengths,
            "class_id": class_ids,
            "text": texts,
            "metadata": metadata
        }

class FeatureEngineeringCollator:
    """
    Wraps base collator to apply feature engineering blocks on the CPU.
    This hides the PyTorch dispatch latency by running on background workers
    instead of blocking the GPU training loop.
    """
    def __init__(self, feature_configs: List[Dict[str, Any]], augmentations: List[nn.Module] = None, base_collator=None):
        self.modules = []
        self.base_collator = base_collator if base_collator else SequenceCollator()
        
        # 1. Standard Augmentations run FIRST on the raw base coordinates
        if augmentations:
            self.modules.extend(augmentations)
            
        # 2. Feature Engineering runs NEXT (calculating kinematics/bones from augmented coordinates)
        if feature_configs:
            from src.core.registry import Registry
            import src.model.layers.blocks  # Populates the 'layers' registry with @register decorators
            for conf in feature_configs:
                block_cls = Registry.get("layers", conf["type"])
                # CRITICAL: Force all feature modules to CPU and eval mode.
                # These are and must remain CPU-only when running on DataLoader workers.
                mod = block_cls(conf).cpu().eval()
                self.modules.append(mod)
                
    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        collated = self.base_collator(batch)
        if not collated or "keypoints" not in collated:
            return collated
            
        kp = collated["keypoints"]  # (B, T, V, C)
        
        with torch.no_grad():
            for mod in self.modules:
                # Ensure the input tensor and module are on CPU before processing
                if kp.is_cuda:
                    kp = kp.cpu()
                kp = mod(kp)
                
        collated["keypoints"] = kp
        return collated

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
            if random.random() < self.stitch_prob and i + 1 < len(indices):
                yield (indices[i], indices[i+1])
                i += 2
            else:
                yield indices[i]
                i += 1

    def __len__(self) -> int:
        return self.dataset_len


class BucketSampler(Sampler):
    """
    Groups samples by similar sequence length to minimize padding waste.
    Ported from v2's HybridBucketSampler.
    
    Strategy:
    1. Split indices into locality chunks
    2. Sort within each chunk by length (local bucketing)
    3. Create batches from sorted sequences (minimal padding)
    4. Shuffle batches across chunks (macro-shuffle for diversity)
    
    Optional max_vram_tokens budget: dynamically caps batch_size x max_T
    to prevent OOM on long-sequence batches.
    """
    def __init__(
        self, 
        lengths: Union[np.ndarray, List[int]],
        batch_size: int,
        shuffle: bool = True,
        max_vram_tokens: int = None,
        locality_chunk_size: int = 5000,
        drop_last: bool = False,
        length_fn=None
    ):
        self._static_lengths = np.asarray(lengths, dtype=np.int64)
        self.length_fn = length_fn
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.max_vram_tokens = max_vram_tokens
        self.locality_chunk_size = locality_chunk_size
        self.drop_last = drop_last
        self.num_samples = len(self._static_lengths)
        
        # Pre-compute batches for __len__
        self.epoch = -1
        self._batches = None

    @property
    def lengths(self):
        if self.length_fn is not None:
            return np.asarray(self.length_fn(), dtype=np.int64)
        return self._static_lengths

    def _build_batches(self):
        """Build batch index lists using bucketing strategy."""
        all_indices = list(range(self.num_samples))
        
        # CRITICAL: Cache lengths ONCE per epoch. 
        # Accessing self.lengths property triggers get_lengths() which is O(Workers)
        # Without this, sorting O(N log N) triggers millions of metadata requests.
        curr_lengths = self.lengths
        
        # Split into locality chunks
        chunks = [
            all_indices[i:i + self.locality_chunk_size] 
            for i in range(0, len(all_indices), self.locality_chunk_size)
        ]
        
        # Shuffle chunks (macro-shuffle)
        if self.shuffle:
            random.shuffle(chunks)
        
        batches = []
        for chunk in chunks:
            # Sort within chunk by length (bucketing)
            chunk.sort(key=lambda i: curr_lengths[i])
            
            if self.max_vram_tokens:
                # Dynamic batching: cap batch_size x max_T
                current_batch = []
                max_len_in_batch = 0
                
                for idx in chunk:
                    seq_len = int(curr_lengths[idx])
                    next_max_len = max(max_len_in_batch, seq_len)
                    next_count = len(current_batch) + 1
                    cost = next_count * next_max_len
                    
                    if cost > self.max_vram_tokens or next_count > self.batch_size:
                        if current_batch:
                            batches.append(current_batch)
                        current_batch = [idx]
                        max_len_in_batch = seq_len
                    else:
                        current_batch.append(idx)
                        max_len_in_batch = next_max_len
                
                if current_batch:
                    if not self.drop_last or len(current_batch) > 1:
                        batches.append(current_batch)
            else:
                # Static batching with sorted indices
                for i in range(0, len(chunk), self.batch_size):
                    batch = chunk[i:i + self.batch_size]
                    if self.drop_last and len(batch) <= 1:
                        continue
                    batches.append(batch)
        
        self._batches = batches
    
    def set_epoch(self, epoch: int):
        """Signal that a new epoch has started. This resets the batch cache."""
        if epoch != self.epoch:
            self.epoch = epoch
            self._batches = None # Trigger rebuild on next iter/len
            
    def __iter__(self) -> Iterator[List[int]]:
        """Yield batches. Rebuilds only if epoch changed."""
        if self._batches is None:
            self._build_batches()
        for batch in self._batches:
            yield batch
            
    def __len__(self) -> int:
        """Total number of batches in current epoch."""
        if self._batches is None:
            self._build_batches()
        return len(self._batches)
