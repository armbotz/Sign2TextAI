import argparse
import logging
import sys
import shutil
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from sklearn.preprocessing import StandardScaler
import json

# Setup Logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def main():
    parser = argparse.ArgumentParser(description="Apply Global Standard Scaler to Processed Data")
    parser.add_argument("--input_dir", type=str, required=True, help="Input directory containing processed parquet files")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory for scaled data")
    args = parser.parse_args()
    
    input_path = Path(args.input_dir)
    output_path = Path(args.output_dir)
    
    if not input_path.exists():
        logger.error(f"Input directory not found: {input_path}")
        return
        
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Identify Shards
    train_shards = sorted(list(input_path.glob("train_data_*.parquet")))
    val_shards = sorted(list(input_path.glob("val_data_*.parquet")))
    
    if not train_shards:
        logger.error("No training shards found!")
        return
        
    logger.info(f"Found {len(train_shards)} training shards and {len(val_shards)} validation shards.")
    
    # --- Phase 1: Fit Scaler (Train Only) ---
    logger.info("--- Phase 1: Fitting Scaler on Training Data ---")
    scaler = StandardScaler()
    
    for shard in tqdm(train_shards, desc="Fitting Scaler"):
        try:
            df = pd.read_parquet(shard)
            # Explode/Flatten keypoints
            # Each row is a sequence. We need to stack all frames from all sequences.
            # keypoints col is usually list of floats.
            
            # Efficient implementation:
            # If stored as flat list, we reshape to (-1, feature_dim)
            if 'keypoints' not in df.columns:
                continue
                
            # Get dimensions from manifest if possible, or infer
            # Assuming manifest exists in input dir
            # But let's verify with the first row
            first_row = df.iloc[0]['keypoints']
            length = df.iloc[0]['length']
            dim = len(first_row) // length
            
            # Stack all data
            # np.concatenate needs list of arrays
            batch_data = []
            for _, row in df.iterrows():
                kps = np.array(row['keypoints'], dtype=np.float32).reshape(-1, dim)
                batch_data.append(kps)
                
            if batch_data:
                batch_matrix = np.concatenate(batch_data, axis=0)
                scaler.partial_fit(batch_matrix)
                
        except Exception as e:
            logger.error(f"Error reading {shard}: {e}")
            
    logger.info(f"Scaler Fitted. Mean: {scaler.mean_[:5]}... Var: {scaler.var_[:5]}...")
    
    # Save Scaler
    scaler_path = output_path / "global_scaler.pkl"
    with open(scaler_path, 'wb') as f:
        pickle.dump(scaler, f)
    logger.info(f"Saved scaler to {scaler_path}")
    
    # --- Phase 2: Transform and Write (Train + Val) ---
    logger.info("--- Phase 2: Transforming Data ---")
    
    all_shards = train_shards + val_shards
    
    for shard in tqdm(all_shards, desc="Transforming Shards"):
        try:
            df = pd.read_parquet(shard)
            
            new_keypoints_col = []
            
            for _, row in df.iterrows():
                kps = np.array(row['keypoints'], dtype=np.float32).reshape(-1, dim)
                length = row['length']
                
                # Transform
                kps_scaled = scaler.transform(kps)
                
                # Flatten back
                new_keypoints_col.append(kps_scaled.flatten())
                
            # Update DataFrame
            df['keypoints'] = new_keypoints_col
            
            # Write to OutputDir
            out_file = output_path / shard.name
            df.to_parquet(out_file, index=False)
            
        except Exception as e:
            logger.error(f"Error transforming {shard}: {e}")
            
    # Copy Manifest
    manifest_src = input_path / "dataset_manifest.json"
    if manifest_src.exists():
        manifest_dest = output_path / "dataset_manifest.json"
        
        # Load and verify dim matches what we detected?
        # Just copy for now, dim shouldn't change with scaling.
        with open(manifest_src, 'r') as f:
            manifest = json.load(f)
            
        # Maybe add metadata about scaling?
        manifest['normalization'] = "global_standard_scaler"
        
        with open(manifest_dest, 'w') as f:
            json.dump(manifest, f, indent=4)
            
        logger.info("Copied dataset_manifest.json")
    else:
        logger.warning("Manifest not found in input!")

    logger.info("Done.")

if __name__ == "__main__":
    main()
