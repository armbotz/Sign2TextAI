import pandas as pd
import pyarrow as pa
import glob
import os
import logging
from typing import Dict, Any, Optional
from src.data.processors.base import AbstractDataProcessor

logger = logging.getLogger(__name__)

class ASLProcessor(AbstractDataProcessor):
    """
    Converts raw Parquet shards (from ASL Citizen) into 
    the optimized Arrow format used by the Runtime.
    """
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(config)
        self.shard_pattern = self.config.get("shard_pattern", "*.parquet")
        self.chunk_size = self.config.get("chunk_size", 1000)

    def process(self, raw_dir: str, output_path: str):
        """
        1. Glob all parquet shards.
        2. Read each shard.
        3. Write to single Arrow file.
        """
        pattern = os.path.join(raw_dir, self.shard_pattern)
        shards = sorted(glob.glob(pattern))
        
        if not shards:
            logger.warning(f"No parquet shards found at {pattern}")
            return

        logger.info(f"Found {len(shards)} shards. Processing...")
        
        writer = None
        sink = None
        
        for shard_path in shards:
            logger.info(f"Reading {shard_path}...")
            df = pd.read_parquet(shard_path)
            
            # Metadata cleaning if needed
            # For ASL Citizen, we typically want 'path', 'gloss', 'split'
            
            table = pa.Table.from_pandas(df)
            
            if writer is None:
                sink = pa.OSFile(output_path, 'wb')
                writer = pa.ipc.new_file(sink, table.schema)
            
            writer.write_table(table)
            
        if writer:
            writer.close()
        if sink:
            sink.close()
            
        logger.info(f"Finished. Arrow file saved to {output_path}")
