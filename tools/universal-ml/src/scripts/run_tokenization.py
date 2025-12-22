import os
import sys
import glob
import json
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import MiniBatchKMeans
import joblib

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
sys.path.append(str(PROJECT_ROOT / "src"))

CONFIG = {
    "data_root": str(PROJECT_ROOT.parent / "data/processed_data"),
    "output_dir": str(PROJECT_ROOT.parent / "data/processed_data_clustered_tokens"),
    "model_save_path": str(PROJECT_ROOT / "models/tokenizer/motion_tokenizer_k2048.pkl"),
    
    "shards_pattern": "train_data_*.parquet",
    "val_shards_pattern": "validation_data_*.parquet",
    
    # Pipeline Params
    "window_size_sec": 1.0,
    "stride_sec": 0.5,
    "max_fit_windows": 2_000_000, 
    "k": 2048,
    "pca_components": 64,
    "batch_size": 4096,
    "seed": 42
}

def load_manifest(data_root):
    manifest_path = Path(data_root) / "dataset_manifest.json"
    if manifest_path.exists():
        with open(manifest_path, 'r') as f:
            return json.load(f)
    return {}

def extract_windows_generator(shard_path, window_frames, stride_frames, feature_dim=804):
    """
    Yields windows one by one to avoid massive memory spikes during transform.
    Or actually, for 'fit', we need a batch.
    Let's keep the list approach but be careful.
    """
    try:
        df = pd.read_parquet(shard_path)
    except Exception:
        return []

    windows_list = []
    
    for idx, row in df.iterrows():
        kps = row.get('keypoints')
        if kps is None: continue
        
        if isinstance(kps, (list, np.ndarray)):
            kps = np.array(kps)
        else:
            kps = np.array(kps) 

        # Handle Shapes
        if len(kps.shape) == 1:
            if kps.size % feature_dim == 0:
                kps = kps.reshape(-1, feature_dim)
            else:
                continue
        if len(kps.shape) == 3:
            T, N, C = kps.shape
            kps = kps.reshape(T, -1)
            
        T, D = kps.shape
        if D != feature_dim or T < window_frames:
            continue
            
        steps = int((T - window_frames) / stride_frames) + 1
        
        for i in range(steps):
            start = int(i * stride_frames)
            end = int(start + window_frames)
            window = kps[start:end, :] 
            
            # Pool
            w_mean = np.mean(window, axis=0)
            w_std = np.std(window, axis=0)
            feature = np.concatenate([w_mean, w_std])
            windows_list.append(feature)
            
    return windows_list

def transform_shard_to_tokens(shard_path, pipeline, window_frames, stride_frames, feature_dim):
    """
    Reads shard, transforms to token sequences, returns new DataFrame.
    """
    df = pd.read_parquet(shard_path)
    new_rows = []
    
    scaler = pipeline['scaler']
    pca = pipeline['pca']
    kmeans = pipeline['kmeans']
    
    for idx, row in df.iterrows():
        kps = row.get('keypoints')
        if kps is None: continue
        kps = np.array(kps)
        
        # Shape handling (dup from extract)
        if len(kps.shape) == 1:
            if kps.size % feature_dim == 0: kps = kps.reshape(-1, feature_dim)
            else: continue
        elif len(kps.shape) == 3:
             kps = kps.reshape(kps.shape[0], -1)
             
        T, D = kps.shape
        if D != feature_dim: continue
        
        # If too short, maybe just 1 window padded? Or skip?
        # For now skip short
        if T < window_frames:
            continue
            
        steps = int((T - window_frames) / stride_frames) + 1
        
        # Extract all windows for this file
        sentence_windows = []
        for i in range(steps):
            start = int(i * stride_frames)
            end = int(start + window_frames)
            window = kps[start:end, :]
            
            w_mean = np.mean(window, axis=0)
            w_std = np.std(window, axis=0)
            sentence_windows.append(np.concatenate([w_mean, w_std]))
            
        if not sentence_windows:
            continue
            
        # Batch Predict for this sentence
        feats = np.stack(sentence_windows) # (S, 1608)
        feats_scaled = scaler.transform(feats)
        feats_pca = pca.transform(feats_scaled)
        token_ids = kmeans.predict(feats_pca)
        
        # Construct new row
        new_row = row.to_dict()
        del new_row['keypoints'] # Remove heavy continuous data
        new_row['token_ids'] = token_ids.tolist() # [int, int, ...]
        new_row['n_tokens'] = len(token_ids)
        new_rows.append(new_row)
        
    return pd.DataFrame(new_rows)

def main():
    print("--- 🚀 ASL Motion Tokenizer ---")
    os.makedirs(CONFIG['output_dir'], exist_ok=True)
    os.makedirs(os.path.dirname(CONFIG['model_save_path']), exist_ok=True)
    
    manifest = load_manifest(CONFIG['data_root'])
    fps = manifest.get('fps', 10) # Default 10? Should correspond to processed data
    # Wait, the processed data is 24fps? 
    # The manifest currently in data/processed_data likely has the fps used to create it.
    
    feature_dim = manifest.get('input_dim', 804)
    if 'total_channels' in manifest: feature_dim = manifest['total_channels']
    
    win_frames = int(CONFIG['window_size_sec'] * fps)
    stride_frames = int(CONFIG['stride_sec'] * fps)
    print(f"FPS: {fps} | Win: {win_frames} | Stride: {stride_frames} | Dim: {feature_dim}")

    # --- PHASE 1: TRAIN (Fit) ---
    print("\n--- Phase 1: Training Tokenizer ---")
    
    # Collect Buffer
    buffer_list = []
    shards = glob.glob(os.path.join(CONFIG['data_root'], CONFIG['shards_pattern']))
    collected = 0
    
    with tqdm(total=CONFIG['max_fit_windows'], desc="Collecting Train Windows") as pbar:
        for shard in shards:
            if collected >= CONFIG['max_fit_windows']: break
            wins = extract_windows_generator(shard, win_frames, stride_frames, feature_dim)
            if not wins: continue
            
            buffer_list.extend(wins)
            count = len(wins)
            collected += count
            pbar.update(count)
            
    # Cap buffer
    if len(buffer_list) > CONFIG['max_fit_windows']:
        buffer_list = buffer_list[:CONFIG['max_fit_windows']]
        
    X_train = np.stack(buffer_list).astype(np.float32)
    print(f"Training on Buffer: {X_train.shape}")
    
    # Pipeline Fit
    print("Fit Scaler...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)
    
    print(f"Fit PCA ({CONFIG['pca_components']})...")
    pca = PCA(n_components=CONFIG['pca_components'], random_state=CONFIG['seed'])
    X_pca = pca.fit_transform(X_scaled)
    
    print(f"Fit KMeans (K={CONFIG['k']})...")
    kmeans = MiniBatchKMeans(
        n_clusters=CONFIG['k'], 
        batch_size=CONFIG['batch_size'],
        random_state=CONFIG['seed'],
        n_init=3,
        max_no_improvement=50
    )
    kmeans.fit(X_pca)
    print(f"Inertia: {kmeans.inertia_:,.2f}")
    
    # Save Model
    pipeline = {'scaler': scaler, 'pca': pca, 'kmeans': kmeans}
    joblib.dump(pipeline, CONFIG['model_save_path'])
    print(f"Model saved to {CONFIG['model_save_path']}")

    # --- PHASE 2: TRANSFORM ---
    print("\n--- Phase 2: Transforming Dataset ---")
    
    all_patterns = [CONFIG['shards_pattern'], CONFIG['val_shards_pattern']]
    all_files = []
    for pat in all_patterns:
        all_files.extend(glob.glob(os.path.join(CONFIG['data_root'], pat)))
        
    print(f"Transforming {len(all_files)} shards...")
    
    total_samples = 0
    
    for shard in tqdm(all_files, desc="Transforming Shards"):
        # Process
        df_tokens = transform_shard_to_tokens(shard, pipeline, win_frames, stride_frames, feature_dim)
        
        if df_tokens.empty:
            print(f"Warning: {Path(shard).name} resulted in empty df.")
            continue
            
        # Save
        fname = Path(shard).name
        out_path = Path(CONFIG['output_dir']) / fname
        df_tokens.to_parquet(out_path, index=False)
        total_samples += len(df_tokens)
        
    # --- PHASE 3: MANIFEST ---
    print("\n--- Phase 3: Updating Manifest ---")
    new_manifest = manifest.copy()
    new_manifest['fps'] = fps # Keep fps
    new_manifest['tokenized'] = True
    new_manifest['vocab_size'] = CONFIG['k']
    new_manifest['window_sec'] = CONFIG['window_size_sec']
    new_manifest['stride_sec'] = CONFIG['stride_sec']
    new_manifest['data_root'] = CONFIG['output_dir']
    
    with open(Path(CONFIG['output_dir']) / "dataset_manifest.json", 'w') as f:
        json.dump(new_manifest, f, indent=2)
        
    print(f"Transformation Complete. {total_samples} samples written.")
    print(f"New data at: {CONFIG['output_dir']}")

if __name__ == "__main__":
    main()
