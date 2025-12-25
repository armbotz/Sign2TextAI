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
    "model_save_dir": str(PROJECT_ROOT / "universal-ml/reports/unsupervised/clustering/models"), # CORRECTED PATH
    
    "shards_pattern": "train_data_*.parquet",
    "val_shards_pattern": "val_data_*.parquet",
    
    # Pipeline Params
    "window_size_sec": 1.0,
    "stride_sec": 0.5,
    "max_fit_windows": 2_000_000, 
    "k_values": [64, 128, 256, 512, 1024, 2048], # Multi-K
    "pca_components": None,   # None = Disable PCA
    "batch_size": 4096,
    "seed": 42,
    
    # Feature Selection
    "use_features": ["geometry"], # Options: ['landmarks', 'geometry'] or subset
}

def load_manifest(data_root):
    manifest_path = Path(data_root) / "dataset_manifest.json"
    if manifest_path.exists():
        with open(manifest_path, 'r') as f:
            return json.load(f)
    return {}

def get_feature_indices(manifest, feature_names):
    """
    Returns a list of indices to keep based on manifest feature_structure.
    Assumes features are concatenated in order of appearance in 'feature_structure' or standard order.
    Standard Order in ASLProject: landmarks, then geometry.
    But manifest 'feature_structure' is a dict. The numeric order depends on how they were concatenated.
    We assume the standard concatenation order: landmarks (0..601), geometry (602..803).
    """
    structure = manifest.get('feature_structure', {})
    if not structure:
        # Fallback: keep all
        return None
        
    # Determine offsets
    # We hardcode the known order because 'feature_structure' dict is unordered in JSON usually, 
    # but the construction is strictly Landmarks then Geometry.
    
    # Landmarks
    lm_dim = 0
    if 'landmarks' in structure:
         lm_dim = structure['landmarks']['dim']
         
    # Geometry
    geo_dim = 0
    if 'geometry' in structure:
         geo_dim = structure['geometry']['dim']
         
    indices = []
    
    current_offset = 0
    
    # 1. Landmarks
    if 'landmarks' in structure:
        end = current_offset + lm_dim
        if 'landmarks' in feature_names:
            indices.extend(range(current_offset, end))
        current_offset = end
        
    # 2. Geometry
    if 'geometry' in structure:
        end = current_offset + geo_dim
        if 'geometry' in feature_names:
            indices.extend(range(current_offset, end))
        current_offset = end
        
    return indices

def extract_windows_generator(shard_path, window_frames, stride_frames, feature_dim=804, feature_indices=None):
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
            
            # Slice Features
            if feature_indices is not None:
                window = window[:, feature_indices]
            
            # Pool (Mean Only)
            w_mean = np.mean(window, axis=0)
            feature = w_mean # Mean Only
            # w_std = np.std(window, axis=0)
            # feature = np.concatenate([w_mean, w_std])
            windows_list.append(feature)
            
    return windows_list

def transform_shard_to_tokens(shard_path, pipeline, window_frames, stride_frames, feature_dim, feature_indices=None):
    """
    Reads shard, transforms to token sequences for ALL Ks, returns new DataFrame.
    """
    df = pd.read_parquet(shard_path)
    new_rows = []
    
    scaler = pipeline['scaler']
    pca = pipeline['pca']
    kmeans_models = pipeline['kmeans_models'] # Dict of K -> Model
    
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
        if T < window_frames:
            continue
            
        steps = int((T - window_frames) / stride_frames) + 1
        
        # Extract all windows for this file
        sentence_windows = []
        for i in range(steps):
            start = int(i * stride_frames)
            end = int(start + window_frames)
            window = kps[start:end, :]
            
            # Slice Features
            if feature_indices is not None:
                window = window[:, feature_indices]
            
            w_mean = np.mean(window, axis=0)
            # w_std = np.std(window, axis=0)
            sentence_windows.append(w_mean) # Mean Only
            
        if not sentence_windows:
            continue
            
        # Batch Predict for this sentence
        feats = np.stack(sentence_windows) # (S, 1608)
        feats = np.stack(sentence_windows) # (S, 1608)
        feats_scaled = scaler.transform(feats)
        
        if pca:
            feats_final = pca.transform(feats_scaled)
        else:
            feats_final = feats_scaled
            
        # Construct new row
        new_row = row.to_dict()
        if 'keypoints' in new_row: del new_row['keypoints'] # Remove heavy data
        if 'mask' in new_row: del new_row['mask'] # Remove redundant mask
        
        # Predict for EACH K
        first_k = True
        for k, kmeans in kmeans_models.items():
            token_ids = kmeans.predict(feats_final)
            new_row[f'token_ids_{k}'] = token_ids.tolist()
            
            # Use the first K to set n_tokens (all same length)
            if first_k:
                new_row['n_tokens'] = len(token_ids)
                first_k = False
                
        new_rows.append(new_row)
        
    return pd.DataFrame(new_rows)

def main():
    print("--- 🚀 ASL Motion Tokenizer (Multi-K) ---")
    os.makedirs(CONFIG['output_dir'], exist_ok=True)
    os.makedirs(CONFIG['model_save_dir'], exist_ok=True)
    
    manifest = load_manifest(CONFIG['data_root'])
    fps = manifest.get('fps', 10) # Default 10? Should correspond to processed data
    # Wait, the processed data is 24fps? 
    # The manifest currently in data/processed_data likely has the fps used to create it.
    
    feature_dim = manifest.get('input_dim', 804)
    if 'total_channels' in manifest: feature_dim = manifest['total_channels']
    
    win_frames = int(CONFIG['window_size_sec'] * fps)
    stride_frames = int(CONFIG['stride_sec'] * fps)
    print(f"FPS: {fps} | Win: {win_frames} | Stride: {stride_frames} | Dim (Original): {feature_dim}")
    
    # Calculate Indices
    feature_indices = get_feature_indices(manifest, CONFIG['use_features'])
    if feature_indices:
        print(f"Features: {CONFIG['use_features']} | Selecting {len(feature_indices)} dimensions.")
        # Update pipeline expectation
        # But wait, feature_dim is passed to check input file. 
        # We process input file (804) -> Slice (202) -> buffer
    else:
        print("Features: ALL (No slicing)")
        
    # --- PHASE 1: TRAIN (Fit) ---
    print("\n--- Phase 1: Training Tokenizer ---")
    
    # Collect Buffer
    buffer_list = []
    shards = glob.glob(os.path.join(CONFIG['data_root'], CONFIG['shards_pattern']))
    collected = 0
    
    with tqdm(total=CONFIG['max_fit_windows'], desc="Collecting Train Windows") as pbar:
        for shard in shards:
            if collected >= CONFIG['max_fit_windows']: break
            wins = extract_windows_generator(shard, win_frames, stride_frames, feature_dim, feature_indices)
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
    pca = None
    if CONFIG['pca_components']:
        pca = PCA(n_components=CONFIG['pca_components'], random_state=CONFIG['seed'])
        X_pca = pca.fit_transform(X_scaled)
    else:
        print("PCA Disabled. Using Scaled Features directly.")
        X_pca = X_scaled
    
    kmeans_models = {}
    
    # Train Multiple K-Means
    for k in CONFIG['k_values']:
        print(f"Fit KMeans (K={k})...")
        kmeans = MiniBatchKMeans(
            n_clusters=k, 
            batch_size=CONFIG['batch_size'],
            random_state=CONFIG['seed'],
            n_init=3,
            max_no_improvement=50
        )
        kmeans.fit(X_pca)
        print(f"  > Inertia (K={k}): {kmeans.inertia_:,.2f}")
        
        # Save Individual Model
        model_path = os.path.join(CONFIG['model_save_dir'], f"motion_tokenizer_k{k}.pkl")
        joblib.dump(kmeans, model_path)
        kmeans_models[k] = kmeans
    
    # Save Full Pipeline (Scaler + PCA + All Models)
    # Actually, let's just keep the dict for transformation memory
    pipeline = {'scaler': scaler, 'pca': pca, 'kmeans_models': kmeans_models}
    
    # Save Pipeline Meta (Scaler/PCA)
    meta_path = os.path.join(CONFIG['model_save_dir'], "tokenizer_pipeline_meta.pkl")
    joblib.dump({'scaler': scaler, 'pca': pca}, meta_path)
    print(f"Pipeline meta saved to {meta_path}")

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
        df_tokens = transform_shard_to_tokens(shard, pipeline, win_frames, stride_frames, feature_dim, feature_indices)
        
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
    new_manifest['k_values'] = CONFIG['k_values'] # List of Ks available
    new_manifest['vocab_size'] = max(CONFIG['k_values']) # Default max? Or just use dynamic
    new_manifest['window_sec'] = CONFIG['window_size_sec']
    new_manifest['stride_sec'] = CONFIG['stride_sec']
    new_manifest['data_root'] = CONFIG['output_dir']
    
    # Update manifest to reflect features used
    if feature_indices:
        # We don't change 'feature_structure' because the underlying data is GONE (replaced by tokens).
        # But maybe we note it.
        new_manifest['token_features'] = CONFIG['use_features']
    
    
    with open(Path(CONFIG['output_dir']) / "dataset_manifest.json", 'w') as f:
        json.dump(new_manifest, f, indent=2)
        
    print(f"Transformation Complete. {total_samples} samples written.")
    print(f"New data at: {CONFIG['output_dir']}")

if __name__ == "__main__":
    main()
