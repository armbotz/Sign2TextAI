import pyarrow as pa
import pyarrow.parquet as pq
from pathlib import Path
from typing import Dict, Any, List
import logging

logger = logging.getLogger(__name__)

# Schema for Training Data
# We might need to make this configurable or import it
TRAIN_SCHEMA = pa.schema([
    ('video_id', pa.string()),
    ('sentence', pa.string()),
    ('keypoints', pa.list_(pa.float32())), # Flattened (T * 86 * 7)
    ('mask', pa.list_(pa.int8())),
    ('length', pa.int32())
])

class ShardWriter:
    def __init__(self, output_dir: Path, split: str, shard_size_mb: int, target_fps: float = None, feature_dim: int = 0):
        self.output_dir = output_dir
        self.split = split
        self.shard_size_limit = shard_size_mb * 1024 * 1024
        self.target_fps = target_fps
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.current_buffer = []
        self.current_size = 0
        self.feature_dim = feature_dim
        
        # Find next shard index
        existing = list(self.output_dir.glob(f"{self.split}_data_*.parquet"))
        if existing:
            indices = []
            for p in existing:
                try:
                    idx = int(p.stem.split('_')[-1])
                    indices.append(idx)
                except:
                    pass
            self.shard_idx = max(indices) + 1 if indices else 0
        else:
            self.shard_idx = 0
            
        self.manifest_written = False
        
    def add(self, row: Dict[str, Any]):
        self.current_buffer.append(row)
        T = row['length']
        # Update size calculation
        # Assuming float32 (4 bytes) * feature_dim * T
        self.current_size += T * (self.feature_dim * 4 + 4)
        
        if self.current_size >= self.shard_size_limit:
            self.flush()
            
    def flush(self):
        if not self.current_buffer:
            return
            
        filename = f"{self.split}_data_{self.shard_idx:04d}.parquet"
        path = self.output_dir / filename
        
        logger.info(f"Writing shard {filename} ({len(self.current_buffer)} samples)...")
        
        # We need to ensure the schema matches what we are writing.
        # If feature_dim changed, the schema might need adjustment if we were strict,
        # but here 'keypoints' is just a list of floats, so it's flexible.
        
        table = pa.Table.from_pylist(self.current_buffer, schema=TRAIN_SCHEMA)
        
        # Add metadata
        fps_val = str(self.target_fps) if self.target_fps else "native"
        metadata = {
            b'target_fps': fps_val.encode('utf-8'),
            b'feature_dim': str(self.feature_dim).encode('utf-8'),
            b'pipeline_version': b"3.0" # TODO: Versioning
        }
        table = table.replace_schema_metadata(metadata)
        
        pq.write_table(table, path, compression='ZSTD')
        
        self.current_buffer = []
        self.current_size = 0
        self.shard_idx += 1

    def write_manifest(self, channels: List[str] = None):
        if not channels:
            # Default fallback if not provided
            channels = ["x", "y", "vx", "vy", "ax", "ay", "confidence"]
            
        manifest_path = self.output_dir / "dataset_manifest.json"
        
        # Assuming 86 landmarks for Holistic (Face mesh subset + Hands + Pose subset)
        # We can try to infer this or pass it in. For now, we calculate from feature_dim.
        # Input Dim 602 / 7 channels = 86 landmarks.
        num_channels = len(channels)
        num_landmarks = self.feature_dim // num_channels if num_channels > 0 and self.feature_dim > 0 else 0
        
        manifest = {
            "version": "1.0",
            "input_dim": self.feature_dim,
            "num_landmarks": num_landmarks,
            "total_channels": num_channels,
            "channels": channels,
            "fps": self.target_fps
        }
        
        import json
        with open(manifest_path, 'w') as f:
            json.dump(manifest, f, indent=4)
        with open(manifest_path, 'w') as f:
            json.dump(manifest, f, indent=4)
        logger.info(f"Saved manifest to {manifest_path}")
        self.manifest_written = True
        
    def close(self):
        self.flush()
        # Only write default manifest if not already written by caller
        if not self.manifest_written:
            self.write_manifest()
