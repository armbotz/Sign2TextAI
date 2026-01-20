import pandas as pd
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import os

def create_debug_data():
    os.makedirs("data", exist_ok=True)
    
    # Matches strict schema 
    data = {
        "video_id": [f"vid_{i}" for i in range(10)],
        "sentence": ["hello world" for _ in range(10)],
        # 20 frames, 1147 features
        "keypoints": [np.random.randn(20 * 1147).astype(np.float32).tolist() for _ in range(10)],
        "length": [20] * 10
    }
    
    df = pd.DataFrame(data)
    table = pa.Table.from_pandas(df)
    pq.write_table(table, "data/debug.parquet")
    print("Created data/debug.parquet")

if __name__ == "__main__":
    create_debug_data()
