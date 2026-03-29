import torch
from torch.utils.data import Dataset, DataLoader
from typing import Dict, Any, Iterator, List, Optional, Union, Tuple
from src.core.block import Block
from src.core.registry import register
from src.data.adapters.base import AbstractDataAdapter
from src.data.loader import SequenceCollator, StitchingSampler, BucketSampler, seed_worker

class BlockDataset(Dataset):
    """
    Internal wrapper to make a SourceBlock + Adapter compatible with PyTorch Dataset.
    """
    def __init__(self, source_block: Block, adapter: AbstractDataAdapter):
        self.source_block = source_block
        self.adapter = adapter
        # We assume the source block supports __len__ if used here
        self.data_len = len(source_block) if hasattr(source_block, '__len__') else 0

    def __len__(self):
        return self.data_len

    def __getitem__(self, index: Union[int, Tuple[int, int]]) -> Dict[str, Any]:
        """
        Supports both single indices and tuples for stitching.
        """
        if isinstance(index, tuple):
            # Stitching logic
            idx1, idx2 = index
            item1 = list(self.source_block.process([idx1]))[0]
            item2 = list(self.source_block.process([idx2]))[0]
            
            # Process through adapter
            res1 = self.adapter.get_item(item1)
            res2 = self.adapter.get_item(item2)
            
            # Concatenate keypoints and tokens
            # Keypoints: (T, V, C)
            kp = torch.cat([res1["keypoints"], res2["keypoints"]], dim=0)
            # Tokens: (L)
            tokens = torch.cat([res1["tokens"], res2["tokens"]], dim=0)
            
            return {
                "keypoints": kp,
                "tokens": tokens,
                "text": res1.get("text", "") + " + " + res2.get("text", ""),
                "metadata": {"stitched": True, "sources": [idx1, idx2]}
            }
        else:
            # Normal single item
            raw_item = list(self.source_block.process([index]))[0]
            return self.adapter.get_item(raw_item)

@register("blocks", "RuntimeLoaderBlock")
class RuntimeLoaderBlock(Block):
    """
    Wraps a Source Block and an Adapter into a PyTorch DataLoader.
    
    Supports two sampler modes:
      - "bucket": BucketSampler (groups similar-length sequences, minimizes padding)
      - "default": StitchingSampler (random sampling with optional stitching)
    """
    def __init__(self, source_block: Block, adapter: AbstractDataAdapter, config: Dict[str, Any]):
        super().__init__(config)
        self.source_block = source_block
        self.adapter = adapter
        
        self.batch_size = config.get("batch_size", 32)
        self.num_workers = config.get("num_workers", 0)
        self.stitch_prob = config.get("stitch_prob", 0.0)
        self.shuffle = config.get("shuffle", True)
        self.pin_memory = config.get("pin_memory", False)
        self.drop_last = config.get("drop_last", False)
        sampler_type = config.get("sampler", "default")

        self.dataset = BlockDataset(self.source_block, self.adapter)
        
        # Augmentations on CPU
        augmentations = config.get("augmentations", [])
        
        # Feature Engineering on CPU
        feature_configs = config.get("feature_engineering", [])
        
        # Prioritize pad_token_id for seq2seq; fallback to blank_index for isolated recognition
        pad_id = config.get("pad_token_id") or config.get("blank_index", 18244)
        base_collator = SequenceCollator(pad_id)
        
        if feature_configs or augmentations:
            from src.data.loader import FeatureEngineeringCollator
            self.collate_fn = FeatureEngineeringCollator(feature_configs, augmentations, base_collator=base_collator)
        else:
            self.collate_fn = base_collator

        # Choose sampler based on config
        if sampler_type == "bucket" and hasattr(source_block, "lengths"):
            max_vram_tokens = config.get("max_vram_tokens", None)
            self.sampler = BucketSampler(
                lengths=source_block.lengths,
                batch_size=self.batch_size,
                shuffle=self.shuffle,
                max_vram_tokens=max_vram_tokens,
                drop_last=self.drop_last,
                length_fn=lambda: source_block.lengths,  # LIVE lengths for current epoch
            )
            # BucketSampler yields lists of indices (batch_sampler), 
            # so DataLoader uses batch_sampler instead of sampler + batch_size
            self.loader = DataLoader(
                self.dataset,
                batch_sampler=self.sampler,
                num_workers=self.num_workers,
                collate_fn=self.collate_fn,
                worker_init_fn=seed_worker,
                pin_memory=self.pin_memory,
                persistent_workers=config.get("persistent_workers", self.num_workers > 0),
                prefetch_factor=config.get("prefetch_factor", 2) if self.num_workers > 0 else None,
            )
        else:
            self.sampler = StitchingSampler(
                len(self.dataset), 
                stitch_prob=self.stitch_prob, 
                shuffle=self.shuffle
            )
            self.loader = DataLoader(
                self.dataset,
                batch_size=self.batch_size,
                sampler=self.sampler,
                num_workers=self.num_workers,
                collate_fn=self.collate_fn,
                worker_init_fn=seed_worker,
                pin_memory=self.pin_memory,
                drop_last=self.drop_last,
                persistent_workers=config.get("persistent_workers", self.num_workers > 0),
                prefetch_factor=config.get("prefetch_factor", 2) if self.num_workers > 0 else None,
            )

    def set_epoch(self, epoch: int):
        """Propagate epoch change to source and sampler for synchronized metadata."""
        if hasattr(self.source_block, "set_epoch"):
            self.source_block.set_epoch(epoch)
        if hasattr(self.sampler, "set_epoch"):
            self.sampler.set_epoch(epoch)
            
    def process(self, data: Any = None) -> Iterator[Dict[str, Any]]:
        """
        Yields batches from the DataLoader.
        """
        for batch in self.loader:
            yield batch

    def __len__(self) -> int:
        return len(self.loader)
