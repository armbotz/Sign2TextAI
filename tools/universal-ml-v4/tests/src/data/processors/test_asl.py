import pytest
import pandas as pd
import os
import tempfile
import pyarrow as pa
from src.data.processors.asl import ASLProcessor

def test_convert_shards():
    """
    Input 2 dummy parquet files.
    Expect: Output 1 merged Arrow file.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        raw_dir = os.path.join(tmpdir, "raw")
        os.makedirs(raw_dir)
        
        output_path = os.path.join(tmpdir, "dataset.arrow")
        
        # Create 2 dummy parquet shards
        df1 = pd.DataFrame({"keypoints": [[1.0]*10], "text": ["a"]})
        df2 = pd.DataFrame({"keypoints": [[2.0]*10], "text": ["b"]})
        
        df1.to_parquet(os.path.join(raw_dir, "shard1.parquet"))
        df2.to_parquet(os.path.join(raw_dir, "shard2.parquet"))
        
        processor = ASLProcessor()
        processor.process(raw_dir, output_path)
        
        # Check output
        assert os.path.exists(output_path)
        with pa.memory_map(output_path) as source:
            table = pa.ipc.open_file(source).read_all()
            assert len(table) == 2
            assert table.column("text").to_pylist() == ["a", "b"]
