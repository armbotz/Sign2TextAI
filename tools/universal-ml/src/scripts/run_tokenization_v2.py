import os
import sys
import glob
import json
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import MiniBatchKMeans
import joblib

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
sys.path.append(str(PROJECT_ROOT / "src"))

CONFIG = {
    "data_root": str(PROJECT_ROOT.parent / "data/processed_data"),
    "output_dir": str(PROJECT_ROOT.parent / "data/processed_data_component_tokens"),
    "model_save_dir": str(PROJECT_ROOT / "universal-ml/reports/unsupervised/clustering/models_v2"),
    
    "shards_pattern": "train_data_*.parquet",
    "val_shards_pattern": "val_data_*.parquet",
    
    # Pipeline Params
    "window_size_sec": 1.0,
    "stride_sec": 0.5,
    "max_fit_windows": 1_000_000, 
    "batch_size": 16384,
    "seed": 42,
    
    # Component Definitions
    "components": {
        "hands": {
            "indices": list(range(44, 65)) + list(range(65, 86)), # Both hands for training? 
            # Actually for SHARING model, we train on stack(LH, RH).
            # So we define sources to pull from.
            "k_values": [64, 256, 1024],
            "input_indices": { # Sub-indices within the 86 landmarks
                "left": range(44, 65),
                "right": range(65, 86)
            }
        },
        "face": {
            "k_values": [64, 256],
            "input_indices": {
                "face": range(8, 44)
            }
        },
        "pose": {
            "k_values": [32, 128],
            "input_indices": {
                "pose": range(0, 8)
            }
        }
    },
    
    "use_channels": [0, 1, 2] # X, Y, Z only
}

def load_manifest(data_root):
    manifest_path = Path(data_root) / "dataset_manifest.json"
    if manifest_path.exists():
        with open(manifest_path, 'r') as f:
            return json.load(f)
    return {}

def extract_xyz_window(kps, indices, num_channels, total_lmk_dim, channels=[0,1,2]):
    """
    Extracts specific landmarks and channels.
    kps: (T, TotalDim) or (TotalDim,)
    Assumes structure: [Landmarks (N*C) | Geometry (G)]
    """
    # 1. Flatten to (T, TotalDim)
    if kps.ndim == 1:
        if kps.shape[0] % total_lmk_dim == 0 and kps.shape[0] == total_lmk_dim:
             # Just one frame of landmarks? Or mixed?
             kps = kps.reshape(1, -1)
    elif kps.ndim == 3:
         kps = kps.reshape(kps.shape[0], -1)
         
    T = kps.shape[0]
    
    # 2. Slice off Geometry part if present
    # We only care about the first `total_lmk_dim` values per frame
    # (assuming landmarks come first, which is standard)
    kps_lmk = kps[:, :total_lmk_dim] # (T, N*C)
    
    # 3. Reshape to (T, 86, C)
    # We know N=86.
    num_lmk = 86
    expected_channels = total_lmk_dim // num_lmk
    
    # Validation
    if total_lmk_dim % num_lmk != 0:
         # Fallback?
         return None
         
    kps_reshaped = kps_lmk.reshape(T, num_lmk, expected_channels)
    
    # 4. Slice Landmarks & Channels
    kps_slice = kps_reshaped[:, indices, :] # (T, NumIndices, C)
    kps_slice = kps_slice[:, :, channels]   # (T, NumIndices, 3)
    
    return kps_slice.reshape(T, -1)

def extract_training_data(shard_path, config, fps, manifest_structure):
    try:
        df = pd.read_parquet(shard_path)
    except:
        return {}
        
    training_data = {k: [] for k in config['components'].keys()}
    
    win_frames = int(config['window_size_sec'] * fps)
    stride_frames = int(config['stride_sec'] * fps)
    
    # Determine Dimensions from Manifest
    lmk_dim = 860 # Default
    if 'landmarks' in manifest_structure:
        lmk_dim = manifest_structure['landmarks']['dim']
    elif 'input_dim' in manifest_structure:
         # Fallback logic if structure missing
         pass
         
    for idx, row in df.iterrows():
        kps = row.get('keypoints')
        if kps is None: continue
        kps = np.array(kps)
        
        # Determine T (Time)
        if kps.ndim == 1:
            # Infer T?
            # If total_dim is 1147. size is T*1147.
            # But we don't know total_dim exactly without manifest or assumption.
            # Let's assume input is correct size.
            pass
        
        # Use extract_xyz_window helper to handle reshaping safely
        # But we need time dimension first.
        # Let's assume input rows are (T, D) or (T, N, C) lists in Parquet
        # pd.read_parquet usually returns numpy arrays or lists.
        
        # Robust Shape Fix:
        # If it's a flat array, we might not know T if we don't know D per frame.
        # But we verify against lmk_dim.
        pass
        
        # Just pass to helper? Helper needs T.
        # Let's reshape inputs to 2D (T, D) here.
        if kps.ndim == 3: #(T, N, C)
            kps = kps.reshape(kps.shape[0], -1)
        elif kps.ndim == 1:
            # Dangerous guess if we don't know D. 
            # Assume D is derived from manifest.
             total_input_dim = 1147 # Default
             if 'input_dim' in config: total_input_dim = config['input_dim']
             
             if kps.size % total_input_dim == 0:
                 kps = kps.reshape(-1, total_input_dim)
             else:
                 # Skip malformed
                 continue
                 
        T = kps.shape[0]
        if T < win_frames: continue
        
        steps = int((T - win_frames) / stride_frames) + 1
        
        for comp_name, comp_cfg in config['components'].items():
            for sub_name, indices in comp_cfg['input_indices'].items():
                
                features = extract_xyz_window(kps, indices, None, lmk_dim, config['use_channels'])
                if features is None: continue
                
                for i in range(steps):
                    start = int(i * stride_frames)
                    end = int(start + win_frames)
                    window = features[start:end, :]
                    training_data[comp_name].append(np.mean(window, axis=0))
                    
    return training_data

def train_models(config, fps, manifest_structure):
    print("\n--- Phase 1: Training Component Models ---")
    
    shards = glob.glob(os.path.join(config['data_root'], config['shards_pattern']))
    
    # 1. Collect Data
    buffers = {k: [] for k in config['components'].keys()}
    collected = {k: 0 for k in config['components'].keys()}
    
    print("Collecting data...")
    # Limit files to avoid huge wait
    for shard in tqdm(shards[:100]): # Use first 100 shards max for training
        if all(c >= config['max_fit_windows'] for c in collected.values()):
            break
            
        data = extract_training_data(shard, config, manifest_fps)
        for k, v in data.items():
            if collected[k] < config['max_fit_windows']:
                buffers[k].extend(v)
                collected[k] += len(v)
                
    # 2. Train
    pipelines = {}
    
    for comp_name, buffer in buffers.items():
        print(f"\nTraining {comp_name} Model (Samples: {len(buffer)})...")
        if not buffer:
            print("Skipping empty buffer.")
            continue
            
        X = np.stack(buffer).astype(np.float32)
        
        # Scaler
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # KMeans Models
        models = {}
        for k in config['components'][comp_name]['k_values']:
            print(f"  > Fit KMeans K={k}...")
            kmeans = MiniBatchKMeans(n_clusters=k, batch_size=config['batch_size'], n_init=3)
            kmeans.fit(X_scaled)
            models[k] = kmeans
            print(f"    Inertia: {kmeans.inertia_:,.2f}")
            
        pipelines[comp_name] = {'scaler': scaler, 'kmeans': models}
        
        # Save
        joblib.dump(pipelines[comp_name], os.path.join(config['model_save_dir'], f"pipeline_{comp_name}.pkl"))
        
    return pipelines

def transform_shard(shard_path, pipelines, config, fps, manifest_structure):
    df = pd.read_parquet(shard_path)
    new_rows = []
    
    win_frames = int(config['window_size_sec'] * fps)
    stride_frames = int(config['stride_sec'] * fps)
    
    # Determine Dimensions from Manifest (Duplicate logic, but needed inside worker if parallelized)
    lmk_dim = 860 # Default
    if 'landmarks' in manifest_structure:
        lmk_dim = manifest_structure['landmarks']['dim']
        
    for idx, row in df.iterrows():
        kps = row.get('keypoints')
        if kps is None: continue
        kps = np.array(kps)
        
        # Robust Shape Fix logic here too?
        # Assuming extract_xyz_window handles the heavy lifting after we flatten.
        if kps.ndim == 3: kps = kps.reshape(kps.shape[0], -1)
        elif kps.ndim == 1:
             total_input_dim = 1147 # Default
             if 'input_dim' in config: total_input_dim = config['input_dim']
             if kps.size % total_input_dim == 0:
                 kps = kps.reshape(-1, total_input_dim)
             else:
                 continue
                 
        T = kps.shape[0]
        if T < win_frames: continue
        
        steps = int((T - win_frames) / stride_frames) + 1
        
        # Prepare Result Dict
        new_row = row.to_dict()
        if 'keypoints' in new_row: del new_row['keypoints']
        if 'mask' in new_row: del new_row['mask']
        
        # Process Each Component Stream
        for comp_name, pipeline in pipelines.items():
            comp_cfg = config['components'][comp_name]
            scaler = pipeline['scaler']
            models = pipeline['kmeans']
            
            # For each sub-source (e.g. left, right)
            for sub_name, indices in comp_cfg['input_indices'].items():
                
                # 1. Extract Windows
                features = extract_xyz_window(kps, indices, None, lmk_dim, config['use_channels'])
                if features is None: continue
                
                windows = []
                for i in range(steps):
                    start = int(i * stride_frames)
                    end = int(start + win_frames)
                    window = features[start:end, :]
                    windows.append(np.mean(window, axis=0)) # Mean Pool
                
                if not windows: continue
                
                X_batch = np.stack(windows)
                X_scaled = scaler.transform(X_batch)
                
                # 2. Predict for Each K
                for k, model in models.items():
                    tokens = model.predict(X_scaled)
                    
                    # Column Name
                    col_name = f"token_ids_{comp_name}_{sub_name}_{k}"
                    if sub_name == comp_name: 
                         col_name = f"token_ids_{comp_name}_{k}"
                         
                    new_row[col_name] = tokens.tolist()
                    
                    # Set n_tokens (once)
                    if 'n_tokens' not in new_row:
                        new_row['n_tokens'] = len(tokens)
                        
        new_rows.append(new_row)
        
    return pd.DataFrame(new_rows)

def train_models(config, fps, manifest_structure):
    print("\n--- Phase 1: Training Component Models ---")
    
    shards = glob.glob(os.path.join(config['data_root'], config['shards_pattern']))
    
    # 1. Collect Data
    buffers = {k: [] for k in config['components'].keys()}
    collected = {k: 0 for k in config['components'].keys()}
    
    print("Collecting data...")
    # Limit files to avoid huge wait
    for shard in tqdm(shards[:100]): # Use first 100 shards max for training
        if all(c >= config['max_fit_windows'] for c in collected.values()):
            break
            
        data = extract_training_data(shard, config, fps, manifest_structure)
        for k, v in data.items():
            if collected[k] < config['max_fit_windows']:
                buffers[k].extend(v)
                collected[k] += len(v)
                
    # 2. Train
    pipelines = {}
    
    for comp_name, buffer in buffers.items():
        print(f"\nTraining {comp_name} Model (Samples: {len(buffer)})...")
        if not buffer:
            print("Skipping empty buffer.")
            continue
            
        X = np.stack(buffer).astype(np.float32)
        
        # Scaler
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # KMeans Models
        models = {}
        for k in config['components'][comp_name]['k_values']:
            print(f"  > Fit KMeans K={k}...")
            kmeans = MiniBatchKMeans(n_clusters=k, batch_size=config['batch_size'], n_init=3)
            kmeans.fit(X_scaled)
            models[k] = kmeans
            print(f"    Inertia: {kmeans.inertia_:,.2f}")
            
        pipelines[comp_name] = {'scaler': scaler, 'kmeans': models}
        
        # Save
        joblib.dump(pipelines[comp_name], os.path.join(config['model_save_dir'], f"pipeline_{comp_name}.pkl"))
        
    return pipelines

def main():
    print("--- 🚀 ASL Component Tokenizer (v2) ---")
    os.makedirs(config['output_dir'], exist_ok=True)
    os.makedirs(config['model_save_dir'], exist_ok=True)
    
    manifest = load_manifest(config['data_root'])
    fps = manifest.get('fps', 10) 
    
    # Get feature structure
    manifest_structure = manifest.get('feature_structure', {})
    
    # Phase 1: Train
    pipelines = train_models(config, fps, manifest_structure)
    
    # Phase 2: Transform
    print("\n--- Phase 2: Transforming Shards ---")
    all_files = glob.glob(os.path.join(config['data_root'], config['shards_pattern'])) + \
                glob.glob(os.path.join(config['data_root'], config['val_shards_pattern']))
                
    total = 0
    for shard in tqdm(all_files):
        df_tokens = transform_shard(shard, pipelines, config, fps, manifest_structure)
        if not df_tokens.empty:
            out_path = Path(config['output_dir']) / Path(shard).name
            df_tokens.to_parquet(out_path, index=False)
            total += len(df_tokens)
            
    # Phase 3: Manifest
    new_manifest = manifest.copy()
    new_manifest['tokenized'] = True
    new_manifest['component_tokenization'] = True
    new_manifest['components'] = config['components']
    new_manifest['data_root'] = config['output_dir']
    
    def make_serializable(obj):
        if isinstance(obj, dict):
            return {k: make_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [make_serializable(v) for v in obj]
        elif isinstance(obj, range):
            return list(obj)
        elif isinstance(obj, (np.int64, np.int32, np.int16)):
            return int(obj)
        elif isinstance(obj, (np.float64, np.float32)):
            return float(obj)
        return obj
        
    final_manifest = make_serializable(new_manifest)
    
    with open(Path(config['output_dir']) / "dataset_manifest.json", 'w') as f:
        json.dump(final_manifest, f, indent=2)
        
    print(f"Done. {total} samples written to {config['output_dir']}")

# Hack to make global config available
config = CONFIG

if __name__ == "__main__":
    main()
