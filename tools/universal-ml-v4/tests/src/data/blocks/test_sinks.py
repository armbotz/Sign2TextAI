import pytest
import os
import tempfile
import pyarrow as pa
from src.data.blocks.sinks import ArrowSinkBlock

def test_write_read_cycle():
    """
    Write 10 items. Close. Open file with PyArrow.
    Expect: File contains 10 rows with correct data.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "test.arrow")
        config = {"output_path": path, "chunk_size": 5}
        sink = ArrowSinkBlock(config)
        
        data = [{"a": i, "b": str(i)} for i in range(10)]
        for item in data:
            sink.process(item)
        sink.close()
        
        # Read back using IPC open_file
        with pa.memory_map(path) as source:
            table = pa.ipc.open_file(source).read_all()
            assert len(table) == 10
            assert table.column("a").to_pylist() == list(range(10))
            assert table.column("b").to_pylist() == [str(i) for i in range(10)]

def test_schema_mismatch():
    """
    Sink expects {'a', 'b'}. Receive {'a', 'c'}.
    Expect: Raise ValueError.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "test.arrow")
        config = {"output_path": path, "schema_fields": ["a", "b"]}
        sink = ArrowSinkBlock(config)
        
        with pytest.raises(ValueError):
            sink.process({"a": 1, "c": 2}) # Missing 'b'

def test_flush_on_close():
    """
    Write items but don't fill chunk. Call close().
    Expect: Data is flushed to disk.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "test_flush.arrow")
        # chunk_size 100, we write 5
        config = {"output_path": path, "chunk_size": 100}
        sink = ArrowSinkBlock(config)
        
        for i in range(5):
            sink.process({"val": i})
        
        # At this point, nothing is written yet because chunk_size is 100
        # Wait, the file might be created but empty
        sink.close()
        
        # Now it should be written
        with pa.memory_map(path) as source:
            table = pa.ipc.open_file(source).read_all()
            assert len(table) == 5
