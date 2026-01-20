import os
import sys
import glob
import torch
import numpy as np
from tqdm import tqdm

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from src.data.preprocessing import StandardScaler
from src.core.config_parser import ConfigParser

def inspect_scaler(config_path):
    print("--- Scaler Inspection Tool ---")
    
    # Load Config to get data pattern
    if not os.path.exists(config_path):
        print(f"Config not found: {config_path}")
        return
        
    config = ConfigParser.load(config_path)
    train_pattern = config["data"]["train_pattern"]
    print(f"Data Pattern: {train_pattern}")
    
    files = glob.glob(train_pattern)
    if not files:
        print("No files found!")
        return

    # Fit Scaler
    print("Fitting Scaler (This may take a minute)...")
    scaler = StandardScaler()
    scaler.fit(files)
    
    if not scaler.fitted:
        print("Scaler failed to fit.")
        return
        
    # Inspect Statistics
    mean = scaler.scaler.mean_
    var = scaler.scaler.var_
    std = np.sqrt(var)
    
    print("\n--- Statistics ---")
    print(f"Feature Vector Size: {mean.shape[0]}")
    
    print(f"Mean (Avg): {np.mean(mean):.6f}")
    print(f"Mean (Min): {np.min(mean):.6f}")
    print(f"Mean (Max): {np.max(mean):.6f}")
    
    print(f"Std (Avg): {np.mean(std):.6f}")
    print(f"Std (Min): {np.min(std):.6f}")
    print(f"Std (Max): {np.max(std):.6f}")
    
    # Check for tiny std
    tiny_std_count = np.sum(std < 1e-5)
    print(f"Features with Std < 1e-5: {tiny_std_count} / {mean.shape[0]}")
    
    if tiny_std_count > 0:
        print("\nWARNING: Some features have very low variance!")
        print("StandardScaler division by (std + eps) might be unstable if eps is small.")
        print("Recommendation: Use larger epsilon (e.g., 1e-4) or check feature validity.")
    
    # Distribution of Values?
    # We can transform a few files and check range.
    print("\nChecking Transformed Range on Sample...")
    sample_file = files[0]
    import pyarrow.parquet as pq
    table = pq.read_table(sample_file, columns=["keypoints"])
    # Helper to load data like preprocessing
    c_arr = table["keypoints"].combine_chunks()
    if hasattr(c_arr, "values"):
        data = c_arr.values.to_numpy().astype(np.float32).reshape(-1, 1147)
    else:
        # Fallback
        # This part assumes structure is consistent with fit
        pass 
         
    # Transform
    normalized = scaler.transform(data)
    
    print(f"Original Range: {np.min(data):.4f} to {np.max(data):.4f}")
    print(f"Normalized Range: {np.min(normalized):.4f} to {np.max(normalized):.4f}")
    
    print("\nDone.")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("config", help="Path to config yaml")
    args = parser.parse_args()
    
    inspect_scaler(args.config)
