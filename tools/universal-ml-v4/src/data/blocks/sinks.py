import pyarrow as pa
import os
from typing import Dict, Any, List, Optional
from src.core.block import Block
from src.core.registry import register

@register("blocks", "ArrowSinkBlock")
class ArrowSinkBlock(Block):
    """
    Writes data to Arrow. Enforces schema consistency and supports chunked writing.
    """
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.output_path = config.get("output_path")
        if not self.output_path:
            raise ValueError("ArrowSinkBlock requires 'output_path' in config.")
        
        # Ensure directory exists
        parent_dir = os.path.dirname(self.output_path)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)
        
        self.schema_fields = config.get("schema_fields") # Optional list of strings
        self.buffer = []
        self.chunk_size = config.get("chunk_size", 1000)
        
        self.sink = None
        self.writer = None

    def process(self, data: Dict[str, Any]):
        """
        Validate data keys match schema. Add to buffer.
        """
        if not self._validate_item(data):
            raise ValueError(f"Item keys {list(data.keys())} do not match expected schema fields {self.schema_fields}")
            
        self.buffer.append(data)
        
        if len(self.buffer) >= self.chunk_size:
            self._flush()

    def _flush(self):
        """
        Write buffer to disk.
        """
        if not self.buffer:
            return
            
        table = pa.Table.from_pylist(self.buffer)
        
        if self.writer is None:
            self.sink = pa.OSFile(self.output_path, 'wb')
            self.writer = pa.ipc.new_file(self.sink, table.schema)
        
        self.writer.write_table(table)
        self.buffer = []

    def close(self):
        """
        Flush buffer and close file.
        """
        self._flush()
        if self.writer:
            self.writer.close()
            self.writer = None
        if self.sink:
            self.sink.close()
            self.sink = None

    def _validate_item(self, item: Dict[str, Any]) -> bool:
        """
        Check if item keys match expected schema.
        """
        if self.schema_fields:
            return all(field in item for field in self.schema_fields)
        return True

    def __del__(self):
        self.close()
