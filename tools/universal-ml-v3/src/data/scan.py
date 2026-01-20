
import pyarrow as pa
import numpy as np
import json
from pathlib import Path
from rich.progress import track

class ScanJob:
    def __init__(self, arrow_path: Path, output_path: Path):
        self.arrow_path = arrow_path
        self.output_path = output_path
        
    def run(self, pretrained_model_name: str = "HuggingFaceTB/SmolLM2-135M-Instruct"):
        """
        Computes Global Mean and Std using Welford's Algorithm (Online).
        Treats all timeframes as independent samples for scaling.
        Dimension: (Features,)
        
        Args:
            pretrained_model_name: If set, skips training and validates loading.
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
                
                try:
                    # List<List<float>> -> values (List) -> values (Float)
                    flat_values = features_col.values.values.to_numpy(zero_copy_only=False)
                except AttributeError:
                    flat_values = features_col.flatten().to_numpy(zero_copy_only=False)
                
                if mean is None:
                    # Infer dim
                    try:
                        first_frame = features_col[0][0].values.to_numpy(zero_copy_only=False)
                    except:
                        first_frame = features_col[0][0].values.to_numpy(zero_copy_only=False)
                    
                    feature_dim = len(first_frame) # e.g. 258
                    mean = np.zeros(feature_dim, dtype=np.float64)
                    M2 = np.zeros(feature_dim, dtype=np.float64)
                
                # Reshape
                data_chunk = flat_values.reshape(-1, feature_dim)
                
                chunk_n = len(data_chunk)
                chunk_mean = np.mean(data_chunk, axis=0)
                chunk_var = np.var(data_chunk, axis=0) 
                chunk_m2 = chunk_var * chunk_n
                
                delta = chunk_mean - mean
                new_n = n + chunk_n
                
                mean = (n * mean + chunk_n * chunk_mean) / new_n
                M2 = M2 + chunk_m2 + (delta ** 2) * (n * chunk_n) / new_n
                n = new_n

        # Finalize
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

        # 2. Tokenizer Strategy
        if pretrained_model_name:
             print(f"Using pretrained tokenizer: {pretrained_model_name}")
             # Verify load
             from src.data.tokenizer import BPETokenizer
             try:
                 _ = BPETokenizer(pretrained_model=pretrained_model_name)
                 print("Pretrained tokenizer loaded successfully.")
             except Exception as e:
                 print(f"WARNING: Failed to load pretrained tokenizer {pretrained_model_name}: {e}")
             return

        # Else Train Custom BPE
        try:
            with pa.OSFile(str(self.arrow_path), 'rb') as source:
                reader = pa.RecordBatchFileReader(source)
                # Check if text column exists in schema
                if "text" in reader.schema.names:
                    print("Training Custom Tokenizer...")
                    def text_gen():
                        for i in range(reader.num_record_batches):
                            batch = reader.get_batch(i)
                            yield from batch.column("text").to_pylist()
                    
                    from src.data.tokenizer import BPETokenizer
                    vocab_path = self.output_path.parent / "tokenizer.json"
                    
                    tokenizer = BPETokenizer(vocab_size=8000)
                    tokenizer.train_from_iterator(text_gen())
                    tokenizer.save(vocab_path)
                    print(f"Tokenizer saved to {vocab_path}")
                else:
                     print("No 'text' column found. Skipping tokenizer training.")
        except Exception as e:
            print(f"Tokenizer training failed: {e}")
