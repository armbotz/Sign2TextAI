import pytest
import pyarrow as pa
import os
import tempfile
from src.data.processors.validator import DataValidator

def test_detect_nan():
    """
    Arrow file contains a NaN (or None in Arrow terms).
    Expect: Return False.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "invalid.arrow")
        
        # Create table with a None/NaN
        table = pa.Table.from_pylist([
            {"keypoints": [1.0, None, 3.0]},
            {"keypoints": [4.0, 5.0, 6.0]}
        ])
        
        with pa.OSFile(path, 'wb') as f:
            with pa.ipc.new_file(f, table.schema) as writer:
                writer.write_table(table)
        
        validator = DataValidator({"allow_nans": False})
        is_valid = validator.validate(path)
        assert is_valid is False

def test_shape_validation():
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "shape_test.arrow")
        
        table = pa.Table.from_pylist([
            {"keypoints": [0.0]*6, "shape": [1, 2, 3]}
        ])
        
        with pa.OSFile(path, 'wb') as f:
            with pa.ipc.new_file(f, table.schema) as writer:
                writer.write_table(table)
        
        # Valid shape
        v1 = DataValidator({"expected_shape": (-1, 2, 3)})
        assert v1.validate(path) is True
        
        # Invalid shape
        v2 = DataValidator({"expected_shape": (-1, 86, 3)})
        assert v2.validate(path) is False
