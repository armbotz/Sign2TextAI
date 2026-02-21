import glob
import os
from typing import Dict, Any, Iterator, List, Optional
import pyarrow as pa
import torch
from src.core.block import Block
from src.core.registry import register

@register("blocks", "FileSourceBlock")
class FileSourceBlock(Block):
    """
    A concrete Data Cell that iterates over files matching a pattern. 
    Ensures deterministic order.
    """
    def __init__(self, config: Dict):
        super().__init__(config)
        self.path = config.get("path")
        self.glob_pattern = config.get("glob_pattern", "*")
        if not self.path:
            raise ValueError("FileSourceBlock requires 'path' in config")

    def process(self, data: Any = None) -> Iterator[Dict[str, Any]]:
        """
        Yields a dictionary {'path': str, 'metadata': dict} for each file found.
        """
        files = self._scan_directory(self.path, self.glob_pattern)
        for f in files:
            yield {"path": f, "metadata": {}}

    def _scan_directory(self, path: str, pattern: str) -> List[str]:
        """
        Helper to perform the glob scan. MUST sort the results to ensure determinism.
        """
        full_pattern = os.path.join(path, pattern)
        files = glob.glob(full_pattern, recursive=True)
        # Filter out directories
        files = [f for f in files if os.path.isfile(f)]
        return sorted(files)

@register("blocks", "LegacyV3SourceBlock")
class LegacyV3SourceBlock(Block):
    """
    Adapts existing V3 Arrow files to the V4 Block interface.
    """
    def __init__(self, config: Dict):
        super().__init__(config)
        self.arrow_path = config.get("arrow_path")
        if not self.arrow_path:
            raise ValueError("LegacyV3SourceBlock requires 'arrow_path' in config.")
        
        self.source = pa.memory_map(self.arrow_path)
        self.reader = pa.ipc.open_file(self.source)
        self.table = self.reader.read_all()

    def process(self, indices: List[int] = None) -> Iterator[Dict]:
        """
        Yields samples from V3 Arrow file, converting on the fly.
        """
        target_indices = indices if indices is not None else range(len(self.table))
        
        for i in target_indices:
            row_dict = self.table.slice(i, 1).to_pydict()
            kp_flat = row_dict['keypoints'][0]
            text = row_dict['text'][0]
            num_frames = row_dict.get('num_frames', [None])[0]
            
            kp = torch.tensor(kp_flat)
            if num_frames:
                kp = kp.view(num_frames, -1, 3)
            
            yield {
                "keypoints": kp,
                "text": text,
                "metadata": {k: v[0] for k, v in row_dict.items() if k not in ['keypoints', 'text']}
            }

    def __len__(self) -> int:
        return len(self.table)

    def close(self):
        if hasattr(self, 'source') and self.source:
            self.source.close()
            self.source = None

@register("blocks", "ArrowSourceBlock")
class ArrowSourceBlock(Block):
    """
    Reads from an Apache Arrow file (Memory Mapped).
    Supports filtering by 'split' column.
    Picklable for multi-worker DataLoader (re-opens file in each worker).
    
    Optimized for performance:
    - Pre-caches text/class_id/shapes at init for O(1) access
    - Uses numpy for keypoint extraction (avoids Python list overhead)
    - Exposes `lengths` for BucketSampler
    """
    def __init__(self, config: Dict):
        super().__init__(config)
        self.arrow_path = config.get("arrow_path")
        if not self.arrow_path:
            raise ValueError("ArrowSourceBlock requires 'arrow_path' in config.")
        
        self.split = config.get("split")
        self._open_file()

    def _open_file(self):
        """Open the Arrow file, read table, and pre-cache lightweight columns."""
        self.source = pa.memory_map(self.arrow_path)
        self.reader = pa.ipc.open_file(self.source)
        self.table = self.reader.read_all()
        self.indices = self._filter_indices()
        
        # Pre-cache lightweight columns for O(1) access per row
        self._cache_columns()

    def _cache_columns(self):
        """Cache text, class_id, and shapes to avoid per-row to_pydict() calls."""
        import numpy as np
        
        # Cache text column
        if 'text' in self.table.column_names:
            all_text = self.table.column('text').to_pylist()
            self._text_cache = [all_text[i] for i in self.indices]
        else:
            self._text_cache = [""] * len(self.indices)
        
        # Cache class_id column
        if 'class_id' in self.table.column_names:
            all_cid = self.table.column('class_id').to_pylist()
            self._class_id_cache = [all_cid[i] for i in self.indices]
        else:
            self._class_id_cache = [-1] * len(self.indices)
        
        # Cache shapes and compute lengths for BucketSampler
        if 'shape' in self.table.column_names:
            all_shapes = self.table.column('shape').to_pylist()
            self._shape_cache = [all_shapes[i] for i in self.indices]
            self._lengths = np.array([s[0] if s else 0 for s in self._shape_cache], dtype=np.int32)
        else:
            self._shape_cache = [None] * len(self.indices)
            self._lengths = np.zeros(len(self.indices), dtype=np.int32)
        
        # Cache the keypoints column reference for fast access
        self._kp_column = self.table.column('keypoints')

    @property
    def lengths(self):
        """Sequence lengths for BucketSampler."""
        return self._lengths

    def __getstate__(self):
        """Exclude unpicklable PyArrow objects from pickle state."""
        state = self.__dict__.copy()
        state.pop("source", None)
        state.pop("reader", None)
        state.pop("table", None)
        state.pop("indices", None)
        # Also exclude cached data that depends on the table
        state.pop("_text_cache", None)
        state.pop("_class_id_cache", None)
        state.pop("_shape_cache", None)
        state.pop("_lengths", None)
        state.pop("_kp_column", None)
        return state

    def __setstate__(self, state):
        """Re-open the Arrow file in the worker process."""
        self.__dict__.update(state)
        self._open_file()

    def _filter_indices(self) -> List[int]:
        if self.split and 'split' in self.table.column_names:
            splits = self.table.column('split').to_pylist()
            return [i for i, s in enumerate(splits) if s == self.split]
        return list(range(len(self.table)))

    def process(self, indices: List[int] = None) -> Iterator[Dict]:
        """
        Yields rows from the Arrow table.
        Uses numpy extraction for keypoints (zero-copy where possible).
        """
        import numpy as np
        
        target_indices = indices if indices is not None else range(len(self.indices))
        
        for local_idx in target_indices:
            # Get the actual table row index
            table_idx = self.indices[local_idx]
            
            # Extract keypoints via numpy (avoids Python list overhead)
            kp_arrow = self._kp_column[table_idx]
            kp_flat = np.array(kp_arrow.as_py(), dtype=np.float32)
            
            # Reshape if shape info available
            shape = self._shape_cache[local_idx]
            if shape:
                kp_flat = kp_flat.reshape(*shape)
            
            kp = torch.from_numpy(kp_flat)
            
            yield {
                "keypoints": kp,
                "text": self._text_cache[local_idx],
                "metadata": {
                    "class_id": self._class_id_cache[local_idx],
                }
            }

    def __len__(self) -> int:
        return len(self.indices)

    def close(self):
        if hasattr(self, 'source') and self.source:
            self.source.close()
            self.source = None

