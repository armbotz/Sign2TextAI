
import pyarrow as pa
import numpy as np
import json
from pathlib import Path
from rich.progress import track

class ScanJob:
    def __init__(self, arrow_path: Path, output_path: Path):
        self.arrow_path = arrow_path
        self.output_path = output_path
        
    def run(self):
        """
        Computes Global Mean and Std using Welford's Algorithm (Online).
        Treats all timeframes as independent samples for scaling.
        Dimension: (Features,)
        """
        if not self.arrow_path.exists():
            raise FileNotFoundError(f"{self.arrow_path} not found.")

        # Welford state
        n = 0
        mean = None
        M2 = None 
        
        with pa.OSFile(str(self.arrow_path), 'rb') as source:
            reader = pa.RecordBatchFileReader(source)
            
            for i in range(reader.num_record_batches):
                batch = reader.get_batch(i)
                # List<List<float>> -> ListArray
                features_col = batch.column("features") 
                print(f"DEBUG: features_col type: {type(features_col)}")
                if hasattr(features_col, "values"):
                     print(f"DEBUG: features_col.values type: {type(features_col.values)}")
                
                # To scale properly, we treat every frame as a data point.
                # features.values gives the flattened underlying float array of ALL frames in the batch.
                # Shape: (BatchTotalFrames * Features,) or we need to reshape if we know Feature dim.
                # But if we assume feature dim is constant 258.
                
                # Let's trust the flatten approach
                try:
                    # List<List<float>> -> values (List) -> values (Float)
                    flat_values = features_col.values.values.to_numpy(zero_copy_only=False)
                except AttributeError:
                    flat_values = features_col.flatten().to_numpy(zero_copy_only=False)
                
                # We need to reshape to (-1, FeatureDim) to compute stats per feature
                # But we don't strictly know feature dim here unless we assume it or read from first sample.
                # Let's infer from first sample of first batch.
                if mean is None:
                    # Infer dim
                    try:
                        # features_col[0] is List<List<float>> (one video)
                        # features_col[0][0] is List<float> (one frame)
                        first_frame = features_col[0][0].values.to_numpy(zero_copy_only=False)
                    except:
                         # Fallback or strict access
                         first_frame = features_col[0][0].values.to_numpy(zero_copy_only=False)
                    
                    feature_dim = len(first_frame) # e.g. 258
                    mean = np.zeros(feature_dim, dtype=np.float64)
                    M2 = np.zeros(feature_dim, dtype=np.float64)
                
                # Reshape
                # Valid check: len(flat_values) % feature_dim == 0
                data_chunk = flat_values.reshape(-1, feature_dim)
                
                # Online update for this chunk
                # For chunk update we can use standard aggregate formulas combined with Chan's method
                # Or simplistically: accumulate sum and sum_sq (sensitive to large numbers) 
                # OR just iterate rows if chunks are small.
                # Better: Combine chunk statistics.
                
                chunk_n = len(data_chunk)
                chunk_mean = np.mean(data_chunk, axis=0)
                chunk_var = np.var(data_chunk, axis=0) # population var
                chunk_m2 = chunk_var * chunk_n
                
                # Combine
                # delta = chunk_mean - mean
                # mean = (n*mean + chunk_n*chunk_mean) / (n + chunk_n)
                # M2 = M2 + chunk_m2 + delta**2 * n * chunk_n / (n + chunk_n)
                
                delta = chunk_mean - mean
                new_n = n + chunk_n
                
                mean = (n * mean + chunk_n * chunk_mean) / new_n
                M2 = M2 + chunk_m2 + (delta ** 2) * (n * chunk_n) / new_n
                n = new_n

        # Finalize
        # Sample or Population? Sklearn Standard Scaler uses std = sqrt(var), usually with ddof=0 for large datasets.
        # We'll use population std (ddof=0)
        variance = M2 / n
        std = np.sqrt(variance)
        
        stats = {
            "mean": mean.tolist(),
            "std": std.tolist(),
            "n_frames": int(n),
            "feature_dim": int(len(mean))
        }
        
        with open(self.output_path, "w") as f:
            json.dump(stats, f)
            
        print(f"Stats saved to {self.output_path}")

        # 2. Train Tokenizer
        # We expect a 'text' column in the Arrow file
        try:
            with pa.OSFile(str(self.arrow_path), 'rb') as source:
                reader = pa.RecordBatchFileReader(source)
                # Check if text column exists in schema
                if "text" in reader.schema.names:
                    print("Training Tokenizer...")
                    # Generator for texts
                    def text_gen():
                        for i in range(reader.num_record_batches):
                            batch = reader.get_batch(i)
                            yield from batch.column("text").to_pylist()
                    
                    from src.data.tokenizer import BPETokenizer
                    # Save tokenizer next to stats.json usually, or defined separately.
                    # Let's assume stats_path is `stats.json`, then vocab is `tokenizer.json`
                    vocab_path = self.output_path.parent / "tokenizer.json"
                    
                    tokenizer = BPETokenizer(vocab_size=8000) # Default 8k?
                    tokenizer.train_from_iterator(text_gen())
                    tokenizer.save(vocab_path)
                    print(f"Tokenizer saved to {vocab_path}")
                else:
                     print("No 'text' column found. Skipping tokenizer training.")
        except Exception as e:
            print(f"Tokenizer training failed: {e}")
