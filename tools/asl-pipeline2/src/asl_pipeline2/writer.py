import pyarrow as pa
import pyarrow.parquet as pq
import pandas as pd
from pathlib import Path
from typing import List, Dict, Any

# Define Schema: 1 row per frame
# frame_index: uint32
# pose: List<Struct<x,y,z>>
# face: List<Struct<x,y,z>>
# left_hand: List<Struct<x,y,z>>
# right_hand: List<Struct<x,y,z>>

LANDMARK_STRUCT = pa.struct([
    ('x', pa.float16()),
    ('y', pa.float16()),
    ('z', pa.float16())
])

POSE_LANDMARK_STRUCT = pa.struct([
    ('x', pa.float16()),
    ('y', pa.float16()),
    ('z', pa.float16()),
    ('visibility', pa.float16())
])

SCHEMA = pa.schema([
    ('frame_index', pa.uint32()),
    ('timestamp', pa.float32()),
    ('pose', pa.list_(POSE_LANDMARK_STRUCT)),
    ('face', pa.list_(LANDMARK_STRUCT)),
    ('left_hand', pa.list_(LANDMARK_STRUCT)),
    ('right_hand', pa.list_(LANDMARK_STRUCT)),
])

class ParquetWriter:
    def __init__(self, output_dir: Path):
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def write_video_data(self, video_name: str, data: List[Dict[str, Any]]):
        """
        Writes a list of frame dictionaries to a parquet file.
        data format: [
            {
                'frame_index': 0, 
                'pose': [{'x':..., 'y':..., 'z':...}, ...], 
                'face': [...], 
                ...
            }, 
            ...
        ]
        """
        if not data:
            return

        out_path = self.output_dir / f"{video_name}.parquet"
        
        # PyArrow is very efficient at converting list-of-dicts with a schema
        table = pa.Table.from_pylist(data, schema=SCHEMA)
        
        # Write with compression
        pq.write_table(table, out_path, compression='ZSTD')
