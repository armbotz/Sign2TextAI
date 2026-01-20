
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
from src.data.tokenizer import BPETokenizer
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
    
    # 2. Run Scan (With Pretrained Default)
    stats_path = temp_dir / "stats.json"
    job = ScanJob(arrow_path, stats_path)
    # We use a dummy string or rely on default.
    # If we rely on default "SmolLM", it might try to download.
    # Let's pass None to test the "Training" path to verify we didn't break legacy.
    # AND because we don't want to download 135M model in a unit test if possible.
    
    job.run(pretrained_model_name=None)
    
    assert stats_path.exists()
    with open(stats_path) as f:
        data = json.load(f)
        assert "mean" in data
        assert "std" in data
        assert len(data["mean"]) == 86 * 3
        
    # Since we passed None, it SHOULD have trained and created tokenizer.json
    assert (temp_dir / "tokenizer.json").exists()

def test_tokenizer_build(temp_dir):
    # BPETokenizer needs a file training or iterator
    tok = BPETokenizer(vocab_size=100) # Small vocab
    texts = ["hello world", "hello universe"]
    
    # Train
    tok.train_from_iterator(texts)
    
    # Check save/load
    save_path = temp_dir / "vocab.json"
    tok.save(save_path)
    assert save_path.exists()
    
    # Load
    tok2 = BPETokenizer()
    tok2.load(save_path)
    
    # Encode/Decode
    ids = tok2.encode("hello universe")
    decoded = tok2.decode(ids)
    
    assert "hello" in decoded
    assert "universe" in decoded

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
    pd.DataFrame({"Video file": ["vid1", "vid2"], "Gloss": ["Hello", "World"]}).to_csv(splits_dir / "train.csv", index=False)
    pd.DataFrame({"Video file": ["vid3"], "Gloss": ["Foo"]}).to_csv(splits_dir / "test.csv", index=False)
    
    # Fake Parquets (vid1, vid3 exist, vid2 missing)
    # New Schema: Structured (pose, face, left_hand, right_hand)
    # We need to construct a PyArrow Table with this schema.
    
    # Define Struct Types matching asl.py
    landmark_struct = pa.struct([('x', pa.float16()), ('y', pa.float16()), ('z', pa.float16())])
    pose_struct = pa.struct([('x', pa.float16()), ('y', pa.float16()), ('z', pa.float16()), ('visibility', pa.float16())])
    
    schema = pa.schema([
        ('frame_index', pa.uint32()),
        ('timestamp', pa.float32()),
        ('pose', pa.list_(pose_struct)),
        ('face', pa.list_(landmark_struct)),
        ('left_hand', pa.list_(landmark_struct)),
        ('right_hand', pa.list_(landmark_struct)),
    ])
    
    def create_fake_structured_data(num_frames=10):
        rows = []
        for i in range(num_frames):
            # Create minimal valid data
            def make_lm(n, is_pose=False):
                lms = []
                for _ in range(n):
                    d = {'x': 0.1, 'y': 0.2, 'z': 0.3}
                    if is_pose: d['visibility'] = 1.0
                    lms.append(d)
                return lms

            rows.append({
                'frame_index': i,
                'timestamp': i * 0.033,
                'pose': make_lm(33, True),
                'face': make_lm(468),
                'left_hand': make_lm(21),
                'right_hand': make_lm(21)
            })
        return rows

    rows = create_fake_structured_data()
    table = pa.Table.from_pylist(rows, schema=schema)
    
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
    out_path = processor.process(output_filename="merged.arrow")
    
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
        
        # Check Labels
        texts = batch.column("text").to_pylist()
        assert "hello" in texts # Lowercased
        assert "foo" in texts # Lowercased

