
import pytest
import shutil
from pathlib import Path
import pyarrow as pa
import numpy as np
import pandas as pd
import json

from src.core.config import ProcessorConfig
from src.data.processors.mock import MockProcessor
from src.data.processors.validator import Validator
from src.data.scan import ScanJob
from src.data.tokenizer import SimpleTokenizer
from src.data.processors.asl import ASLCitizenProcessor

@pytest.fixture
def temp_dir(tmp_path):
    yield tmp_path
    shutil.rmtree(tmp_path, ignore_errors=True)

def test_mock_processor(temp_dir):
    processor = MockProcessor(temp_dir, num_samples=10)
    out_path = processor.process("mock.arrow")
    
    assert out_path.exists()
    assert (temp_dir / "manifest.json").exists()
    
    validator = Validator(out_path)
    assert validator.validate()

def test_scan_job(temp_dir):
    # 1. Gen mock data
    processor = MockProcessor(temp_dir, num_samples=20)
    arrow_path = processor.process()
    
    # 2. Run Scan
    stats_path = temp_dir / "stats.json"
    job = ScanJob(arrow_path, stats_path)
    job.run()
    
    assert stats_path.exists()
    with open(stats_path) as f:
        data = json.load(f)
        assert "mean" in data
        assert "std" in data
        assert len(data["mean"]) == 86 * 3

def test_tokenizer_build():
    tok = SimpleTokenizer()
    texts = ["hello", "world"]
    tok.build_vocab(texts)
    
    assert "h" in tok.vocab
    assert "<sos>" in tok.vocab
    encoded = tok.encode("hello")
    decoded = tok.decode(encoded)
    assert decoded == "hello"

def test_asl_merge_logic(temp_dir):
    """
    Simulate ASL conversion stage by making fake parquets and Config 
    pointing to temp_dir.
    """
    # Setup directories
    raw_dir = temp_dir / "raw"
    splits_dir = raw_dir / "splits"
    kp_dir = temp_dir / "processed" / "keypoints"
    splits_dir.mkdir(parents=True)
    kp_dir.mkdir(parents=True)
    
    # Fake CSVs
    pd.DataFrame({"Video file": ["vid1", "vid2"]}).to_csv(splits_dir / "train.csv", index=False)
    pd.DataFrame({"Video file": ["vid3"]}).to_csv(splits_dir / "test.csv", index=False)
    
    # Fake Parquets (vid1, vid3 exist, vid2 missing)
    # Shape: 10 frames, 258 feats
    df_fake = pd.DataFrame(np.random.rand(10, 258), columns=[f"f{i}" for i in range(258)])
    table = pa.Table.from_pandas(df_fake)
    
    import pyarrow.parquet as pq
    pq.write_table(table, kp_dir / "vid1.parquet")
    pq.write_table(table, kp_dir / "vid3.parquet")
    
    # Config
    conf = ProcessorConfig(
        raw_path=str(raw_dir),
        keypoints_export_path=str(kp_dir),
        merge_splits=["train", "test"],
        rerun_conversion=True
    )
    
    processor = ASLCitizenProcessor(conf)
    # Skip extraction, test conversion
    out_path = processor.process("merged.arrow")
    
    assert out_path.exists()
    
    # Read back
    with pa.OSFile(str(out_path), 'rb') as source:
        reader = pa.RecordBatchFileReader(source)
        # Should have 2 samples (vid1, vid3). vid2 omitted.
        assert reader.num_record_batches == 1 # Usually one batch if small?
        batch = reader.get_batch(0)
        assert len(batch) == 2
        ids = batch.column("video_id").to_pylist()
        assert "vid1" in ids
        assert "vid3" in ids
        assert "vid2" not in ids

