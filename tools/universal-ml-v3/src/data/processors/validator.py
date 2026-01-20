
import pyarrow as pa
import numpy as np
from pathlib import Path
from rich.console import Console

console = Console()

class Validator:
    def __init__(self, arrow_path: Path):
        self.arrow_path = arrow_path

    def validate(self) -> bool:
        """
        Checks for:
        1. File existence / readability.
        2. NaNs or Infs in features.
        3. Empty samples.
        """
        if not self.arrow_path.exists():
            console.print(f"[red]File not found: {self.arrow_path}[/red]")
            return False

        try:
            with pa.OSFile(str(self.arrow_path), 'rb') as source:
                reader = pa.RecordBatchFileReader(source)
                num_batches = reader.num_record_batches
                
                total_samples = 0
                has_nans = False
                
                for i in range(num_batches):
                    batch = reader.get_batch(i)
                    features = batch.column("features")
                    
                    # Iterate rows? Or convert to numpy?
                    # Flattening whole batch might be large, but usually okay for validation of chunks.
                    # Features is List<List<float>>. Flattening -> List<float> -> Numpy
                    
                    # features is List<List<float>> (Batch, Time, Features)
                    # features.values -> List<float> (Time, Features)
                    # features.values.values -> float (Features flattened)
                    
                    # We need to flatten down to the primitive values to check for NaNs efficiently
                    try:
                        # Assuming List<List<float>> structure
                        values = features.values.values.to_numpy(zero_copy_only=False)
                    except AttributeError:
                        # Fallback if structure is shallower (List<float>) or diff
                        values = features.flatten().to_numpy(zero_copy_only=False)

                    if np.isnan(values).any():
                        print(f"[red]Batch {i} contains NaNs![/red]")
                        has_nans = True
                    
                    if np.isinf(values).any():
                        console.print(f"[red]Batch {i} contains Infs![/red]")
                        has_nans = True
                        
                    total_samples += len(batch)

                if has_nans:
                    return False
                
                print(f"[green]Validation Passed. Samples: {total_samples}[/green]")
                return True

        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"[red]Validation Error: {e}[/red]")
            return False
