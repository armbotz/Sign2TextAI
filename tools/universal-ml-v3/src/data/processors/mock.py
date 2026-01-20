
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from pathlib import Path
from typing import Dict, Any, List
from tqdm import tqdm

from src.data.processors.base import AbstractProcessor
from src.data.constants import SELECTED_INDICES

class MockProcessor(AbstractProcessor):
    def __init__(self, output_dir: Path, num_samples: int = 100, max_frames: int = 50):
        super().__init__(output_dir)
        self.num_samples = num_samples
        self.max_frames = max_frames
        self.num_keypoints = len(SELECTED_INDICES) # Should be 86

    def process(self, output_filename: str = "mock.arrow") -> Path:
        """
        Generates synthetic data and saves to Arrow.
        Schema:
            video_id: string
            keypoints: list<item: list<item: float>> (Time, 86, 3) flattened or structured?
            # We usually flatten to (Time, 86*3) or keep specific dims.
            # Ideally: (Time, Nodes=86, 3)
            # PyArrow handles nested lists well.
        """
        output_path = self.output_dir / output_filename
        
        # 1. Generate Data
        data = []
        video_ids = []
        
        print(f"Generating {self.num_samples} mock samples...")
        
        for i in tqdm(range(self.num_samples)):
            seq_len = np.random.randint(10, self.max_frames)
            # Shape: (Time, NumKeypoints, 3)
            # Values in [0, 1] essentially
            frames = np.random.rand(seq_len, self.num_keypoints, 3).astype(np.float32)
            
            data.append(frames.flatten().tolist()) # Flattening for simplicity in initial arrow, can perform reshape 
            # Actually, let's keep it structured if possible, but List<List<List<float>>> is heavy.
            # Flatten to (Time, 86 * 3) or just keep as flat lists and store shape info.
            # Optimized Approach: Store as Tensor column if using custom reader, but standard Arrow is List<List<float>> for (Time, Feats).
            # Let's do: List<List<float>> where inner is (86*3)
            
            # Re-flattening to (Time, Features)
            # frames = frames.reshape(seq_len, -1) # (Time, 258)
            # data.append([row.tolist() for row in frames])
            video_ids.append(f"mock_{i:04d}")

        # 2. Build Arrow Table
        # Schema: 
        #   video_id: str
        #   features: List[List[float32]]
        
        # We need to construct this carefully using pyarrow arrays
        # Since 'data' is length N, and each item is length Time, and each subitem is length 258.
        
        # Constructing column-wise
        # Because lengths vary, we can't just numpy it all.
        
        features_array = []
        for i in range(self.num_samples):
             seq_len = np.random.randint(10, self.max_frames)
             # (Time, 258)
             feats = np.random.rand(seq_len, self.num_keypoints * 3).astype(np.float32)
             features_array.append(feats)

        # PyArrow List Array creation
        # Convert list of 2D numpy arrays to PyArrow Array of Lists
        # Actually easiest is:
        # col_features = pa.array([x.tolist() for x in features_array], type=pa.list_(pa.list_(pa.float32())))
        
        # Let's use a simpler schema for PyArrow efficiency if possible: 
        # But for now, List<List<float>> is standard for Variable Length Time Sequences.
        
        col_features = pa.array([x.tolist() for x in features_array])
        col_ids = pa.array(video_ids, type=pa.string())
        col_text = pa.array(["dummy label"] * self.num_samples, type=pa.string())
        
        table = pa.Table.from_arrays(
            [col_ids, col_features, col_text],
            names=["video_id", "features", "text"]
        )
        
        # 3. Write
        with pa.OSFile(str(output_path), 'wb') as sink:
            with pa.RecordBatchFileWriter(sink, table.schema) as writer:
                writer.write_table(table)
                
        # 4. Save Manifest
        self.save_manifest({
            "num_samples": self.num_samples,
            "feature_dim": self.num_keypoints * 3,
            "type": "mock"
        })
        
        return output_path
