import os
import sys
import glob
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import MiniBatchKMeans
import joblib
from joblib import Parallel, delayed

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
sys.path.append(str(PROJECT_ROOT / "src"))

# --- CONFIGURATION ---
CONFIG = {
    "data_root": str(PROJECT_ROOT.parent / "data/processed_data"), # Pointing to data/processed_data
    "shards_pattern": "train_data_*.parquet",
    "output_dir": str(PROJECT_ROOT / "reports/clustering"),
    "val_shards_pattern": "val_data_*.parquet",
    "max_val_windows": 50_000,
    
    # Windowing
    "window_size_sec": 1.0,   
    "stride_sec": 0.5,        
    "fps_default": 10, # Fallback if manifest missing
    
    # Sampling Cap
    "max_windows_for_fit": 2000_000, 
    
    # Model Params
    "k_values": [256, 512, 1024, 2048, 4096], # Expanding search to find plateau
    "pca_components": 64,     
    "partial_fit_batch": 4096, # Increased for speed
    "seed": 42,
    "n_jobs": -1 # Use all cores
}

def load_manifest(data_root):
    manifest_path = Path(data_root) / "dataset_manifest.json"
    if manifest_path.exists():
        with open(manifest_path, 'r') as f:
            return json.load(f)
    return {}

def extract_windows_from_shard(shard_path, window_frames, stride_frames, feature_dim=804):
    """
    Reads a parquet shard, extracts windows from each sentence.
    Returns a list of pooled feature vectors (W, feature_dim*2).
    """
    try:
        df = pd.read_parquet(shard_path)
    except Exception as e:
        print(f"Error reading {shard_path}: {e}")
        return []

    windows_list = []
    
    # Iterate over sentences
    for idx, row in df.iterrows():
        kps = row.get('keypoints')
        if kps is None:
            continue
            
        # Ensure numpy
        if isinstance(kps, (list, np.ndarray)):
            kps = np.array(kps)
        else:
            kps = np.array(kps) 

        # Handle Shapes
        if len(kps.shape) == 1:
            # If 1D, assume flattened (T * Dim)
            # Try to reshape using known dim
            if kps.size % feature_dim == 0:
                kps = kps.reshape(-1, feature_dim)
            else:
                continue
                
        if len(kps.shape) == 3:
            # (T, Nodes, 3) -> Flatten to (T, Nodes*3)
            T, N, C = kps.shape
            kps = kps.reshape(T, -1)
            
        T, D = kps.shape
        
        # Check Dim Match
        if D != feature_dim:
             continue
        
        if T < window_frames:
            continue
            
        # Slide
        steps = int((T - window_frames) / stride_frames) + 1
        
        for i in range(steps):
            start = int(i * stride_frames)
            end = int(start + window_frames)
            
            window = kps[start:end, :] # (WinSize, D)
            
            # POOLING: Mean + Std over time
            w_mean = np.mean(window, axis=0) # (D,)
            w_std = np.std(window, axis=0)   # (D,)
            
            feature = np.concatenate([w_mean, w_std]) # (2D,)
            windows_list.append(feature)
            
    return windows_list

def fit_single_k(k, X_train, X_val, batch_size, seed):
    """
    Fits on Train, Evaluates on Train & Val.
    Returns: (k, mean_inertia_train, mean_inertia_val)
    """
    print(f"  Fitting K={k}...")
    kmeans = MiniBatchKMeans(
        n_clusters=k, 
        batch_size=batch_size,
        random_state=seed,
        n_init=3,
        max_no_improvement=20
    )
    kmeans.fit(X_train)
    
    # Inertia = Sum of Squared Distances
    inertia_train = kmeans.inertia_
    
    # Score = Negative Inertia
    inertia_val = -kmeans.score(X_val)
    
    # Normalize by N samples (Mean Squared Distance)
    msd_train = inertia_train / X_train.shape[0]
    msd_val = inertia_val / X_val.shape[0]
    
    print(f"  ✅ K={k}: Train MSD={msd_train:.2f}, Val MSD={msd_val:.2f}")
    return k, msd_train, msd_val

def collect_buffer(shards_pattern, max_windows, win_frames, stride_frames, feature_dim, desc="Collecting"):
    buffer_list = []
    shards = glob.glob(os.path.join(CONFIG['data_root'], shards_pattern))
    
    collected_count = 0
    with tqdm(total=max_windows, desc=desc) as pbar:
        for shard in shards:
            if collected_count >= max_windows:
                break
            
            new_windows = extract_windows_from_shard(shard, win_frames, stride_frames, feature_dim=feature_dim)
            if not new_windows:
                continue
                
            buffer_list.extend(new_windows)
            count = len(new_windows)
            collected_count += count
            pbar.update(count)
            
    if buffer_list:
        if len(buffer_list) > max_windows:
            buffer_list = buffer_list[:max_windows]
        return np.stack(buffer_list).astype(np.float32)
    return None

def main():
    
    print(f"--- ASL Clustering Analysis (Train vs Val) ---")
    print(f"Config: {json.dumps(CONFIG, indent=2)}")
    
    os.makedirs(CONFIG['output_dir'], exist_ok=True)
    
    # 1. Setup Data
    manifest = load_manifest(CONFIG['data_root'])
    fps = manifest.get('fps', CONFIG['fps_default'])
    # Try to find input_dim
    feature_dim = manifest.get('input_dim', 804) 
    # Or 'total_channels'
    if 'total_channels' in manifest:
        feature_dim = manifest['total_channels']
        
    win_frames = int(CONFIG['window_size_sec'] * fps)
    stride_frames = int(CONFIG['stride_sec'] * fps)
    
    print(f"FPS: {fps} | Window: {win_frames} frames | Stride: {stride_frames} frames")
    print(f"Expected Feature Dim: {feature_dim}")
    
    # 2. Collect TRAIN Buffer
    X_train = collect_buffer(CONFIG['shards_pattern'], CONFIG['max_windows_for_fit'], win_frames, stride_frames, feature_dim, "Train Windows")
    if X_train is None:
        print("❌ Critical: No Train windows!")
        return
    print(f"Train Buffer: {X_train.shape}")

    # 3. Collect VAL Buffer
    X_val = collect_buffer(CONFIG['val_shards_pattern'], CONFIG['max_val_windows'], win_frames, stride_frames, feature_dim, "Val Windows")
    if X_val is None:
        print("⚠️ Warning: No Validation windows found. Will evaluate on Train only.")
        X_val = X_train # Fallback to prevent crash, but prints will be identical
    else:
        print(f"Val Buffer: {X_val.shape}")
    
    # 4. Preprocessing
    print("Fitting Scaler/PCA on Train...")
    scaler = StandardScaler()
    scaler.fit(X_train)
    
    X_train_scaled = scaler.transform(X_train).astype(np.float32)
    X_val_scaled = scaler.transform(X_val).astype(np.float32)
    
    pca = PCA(n_components=CONFIG['pca_components'], random_state=CONFIG['seed'])
    pca.fit(X_train_scaled)
    
    X_train_pca = pca.transform(X_train_scaled).astype(np.float32)
    X_val_pca = pca.transform(X_val_scaled).astype(np.float32)
    
    explained_var = np.sum(pca.explained_variance_ratio_)
    print(f"PCA Explained Variance: {explained_var:.4f}")
    
    # 5. Clustering Comparison
    print(f"Running Clustering (Parallel n_jobs={CONFIG['n_jobs']})...")
    
    results = Parallel(n_jobs=CONFIG['n_jobs'])(
        delayed(fit_single_k)(k, X_train_pca, X_val_pca, CONFIG['partial_fit_batch'], CONFIG['seed']) 
        for k in CONFIG['k_values']
    )
    
    results.sort(key=lambda x: x[0])
    k_vals = [r[0] for r in results]
    msd_train = [r[1] for r in results]
    msd_val = [r[2] for r in results]
            
    # Save Results
    results_path = Path(CONFIG['output_dir']) / "results_val.txt"
    with open(results_path, "w") as f:
        f.write(f"FPS: {fps}\nTrain Size: {len(X_train)}\nVal Size: {len(X_val)}\nPCA Var: {explained_var}\n\n")
        for k, mt, mv in zip(k_vals, msd_train, msd_val):
            f.write(f"K={k}: TrainMSD={mt:,.2f} | ValMSD={mv:,.2f}\n")
            
    # 6. Plotting
    print("Generating Plot...")
    plt.figure(figsize=(10, 6))
    plt.plot(k_vals, msd_train, marker='o', label='Train MSD', linewidth=2)
    plt.plot(k_vals, msd_val, marker='x', label='Val MSD', linewidth=2, linestyle='--')
    
    plt.title(f"Clustering Stability (Mean Sq Distance)\nTrain={len(X_train)}, Val={len(X_val)}")
    plt.xlabel("Number of Clusters (K)")
    plt.ylabel("Mean Squared Distance (Inertia / N)")
    plt.legend()
    plt.grid(True)
    
    plot_path = Path(CONFIG['output_dir']) / "elbow_curve_val.png"
    plt.savefig(plot_path)
    print(f"Plot saved to {plot_path}")
    print("Done.")

if __name__ == "__main__":
    main()
