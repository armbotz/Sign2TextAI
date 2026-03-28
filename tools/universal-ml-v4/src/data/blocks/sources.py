import glob
import os
import logging
from typing import Dict, Any, Iterator, List, Optional
import pyarrow as pa
import torch
from src.core.block import Block
from src.core.registry import register
logger = logging.getLogger(__name__)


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
        """Open the Arrow file, read table, and setup column references without Python caching."""
        self.source = pa.memory_map(self.arrow_path)
        self.reader = pa.ipc.open_file(self.source)
        self.table = self.reader.read_all()
        self.indices = self._filter_indices()
        
        # Keep PyArrow column references for binary blob / O(1) zero-copy reads
        self._kp_column = self.table.column('keypoints') if 'keypoints' in self.table.column_names else None
        self._text_column = self.table.column('text') if 'text' in self.table.column_names else None
        self._class_id_column = self.table.column('class_id') if 'class_id' in self.table.column_names else None
        self._shape_column = self.table.column('shape') if 'shape' in self.table.column_names else None
        
        # Lazy lengths, computed only when requested by BucketSampler in the Main Process
        self._lengths_cache = None

    @property
    def lengths(self):
        """Sequence lengths for BucketSampler. Evaluated lazily to prevent worker overhead."""
        import numpy as np
        if self._lengths_cache is None:
            lengths = np.zeros(len(self.indices), dtype=np.int32)
            if self._shape_column is not None:
                for local_idx, table_idx in enumerate(self.indices):
                    shape_val = self._shape_column[table_idx].as_py()
                    lengths[local_idx] = shape_val[0] if shape_val else 0
            self._lengths_cache = lengths
        return self._lengths_cache

    def __getstate__(self):
        """Exclude unpicklable PyArrow objects from pickle state."""
        state = self.__dict__.copy()
        state.pop("source", None)
        state.pop("reader", None)
        state.pop("table", None)
        state.pop("indices", None)
        state.pop("_kp_column", None)
        state.pop("_text_column", None)
        state.pop("_class_id_column", None)
        state.pop("_shape_column", None)
        state.pop("_lengths_cache", None)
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
        Yields rows with keypoints read as binary blobs.
        np.frombuffer() is near-zero-copy — no Python float objects created.
        """
        import numpy as np
        
        target_indices = indices if indices is not None else range(len(self.indices))
        
        for local_idx in target_indices:
            table_idx = self.indices[local_idx]
            
            # Binary blob → numpy: one memcpy, zero Python objects
            if self._kp_column is not None:
                kp_blob = self._kp_column[table_idx].as_py()
                kp = np.frombuffer(kp_blob, dtype=np.float32).copy()
                
                if self._shape_column is not None:
                    shape = self._shape_column[table_idx].as_py()
                    if shape:
                        kp = kp.reshape(*shape)
                kp = torch.from_numpy(kp)
            else:
                kp = torch.empty(0)
            
            text_val = self._text_column[table_idx].as_py() if self._text_column is not None else ""
            class_id_val = self._class_id_column[table_idx].as_py() if self._class_id_column is not None else -1
            
            yield {
                "keypoints": kp,
                "text": text_val,
                "metadata": {
                    "class_id": class_id_val,
                }
            }

    def __len__(self) -> int:
        return len(self.indices)

    def close(self):
        if hasattr(self, 'source') and self.source:
            self.source.close()
            self.source = None

