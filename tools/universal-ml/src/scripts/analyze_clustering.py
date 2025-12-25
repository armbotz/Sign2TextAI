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
    # Data Paths
    "data_root": str(PROJECT_ROOT.parent / "data/processed_data"),
    "shards_pattern": "train_data_*.parquet",
    "val_shards_pattern": "val_data_*.parquet",
    "output_dir": str(PROJECT_ROOT / "universal-ml/reports/unsupervised/clustering/analysis"),
    
    # Data Config
    "fps_default": 10,
    "max_windows_for_fit": 400_000, 
    "max_val_windows": 50_000,
    
    # Windowing
    "window_size_sec": 1.0,   
    "stride_sec": 0.5,        
    
    # Grid Search Parameters
    "use_std_options": [False, True], # Mean-only vs Mean+Std
    "pca_components_options": [16, 32, 64],
    "k_values": [64, 128, 256, 512],
    
    # Fitting Params
    "partial_fit_batch": 4096, 
    "seed": 42,
    "n_jobs": -1 
}

def load_manifest(data_root):
    manifest_path = Path(data_root) / "dataset_manifest.json"
    if manifest_path.exists():
        with open(manifest_path, 'r') as f:
            return json.load(f)
    return {}

def extract_windows_from_shard(shard_path, window_frames, stride_frames, feature_dim, use_std=False):
    """
    Reads a shard, extracts windows, applies pooling (Mean or Mean+Std).
    """
    try:
        df = pd.read_parquet(shard_path)
    except Exception as e:
        print(f"Error reading {shard_path}: {e}")
        return []

    windows_list = []
    
    for idx, row in df.iterrows():
        kps = row.get('keypoints')
        if kps is None: continue
        
        # Normalize to numpy
        kps = np.array(kps)
        
        # Handle Flattened vs (T, N, C)
        if len(kps.shape) == 1:
            if kps.size % feature_dim == 0:
                kps = kps.reshape(-1, feature_dim)
            else:
                continue # Skip invalid mismatch
        elif len(kps.shape) == 3:
            kps = kps.reshape(kps.shape[0], -1)
            
        T, D = kps.shape
        if D != feature_dim: continue
        
        if T < window_frames: continue
            
        # Sliding Window
        steps = int((T - window_frames) / stride_frames) + 1
        
        for i in range(steps):
            start = int(i * stride_frames)
            end = int(start + window_frames)
            
            window = kps[start:end, :] # (Win, D)
            
            # --- POOLING ---
            w_mean = np.mean(window, axis=0) # (D,)
            
            if use_std:
                w_std = np.std(window, axis=0) # (D,)
                feature = np.concatenate([w_mean, w_std]) # (2D,)
            else:
                feature = w_mean # (D,)
                
            windows_list.append(feature)
            
    return windows_list

def collect_buffer(shards_pattern, max_windows, win_frames, stride_frames, feature_dim, use_std, desc="Collecting"):
    buffer_list = []
    full_pattern = os.path.join(CONFIG['data_root'], shards_pattern)
    shards = glob.glob(full_pattern)
    
    collected_count = 0
    with tqdm(total=max_windows, desc=f"{desc} (Std={use_std})") as pbar:
        for shard in shards:
            if collected_count >= max_windows:
                break
            
            new_windows = extract_windows_from_shard(shard, win_frames, stride_frames, feature_dim, use_std=use_std)
            if not new_windows:
                continue
                
            buffer_list.extend(new_windows)
            count = len(new_windows)
            collected_count += count
            pbar.update(count)
            
    if buffer_list:
        # Trim if exceeded
        if len(buffer_list) > max_windows:
            buffer_list = buffer_list[:max_windows]
        return np.stack(buffer_list).astype(np.float32)
    return None

def fit_evaluate_k(k, X_train_pca, X_val_pca, batch_size, seed, config_name):
    """
    Fits KMeans for a single K, calculates metrics and distribution stats.
    Returns dictionary of results.
    """
    kmeans = MiniBatchKMeans(
        n_clusters=k, 
        batch_size=batch_size,
        random_state=seed,
        n_init=3,
        max_no_improvement=20
    )
    kmeans.fit(X_train_pca)
    
    # 1. Inertia / MSD
    inertia_train = kmeans.inertia_
    score_val = kmeans.score(X_val_pca) # Negative Inertia
    
    msd_train = inertia_train / X_train_pca.shape[0]
    msd_val = -score_val / X_val_pca.shape[0]
    
    # 2. Distribution Analysis (on Train)
    labels = kmeans.labels_
    counts = np.bincount(labels, minlength=k)
    # Sort counts for plotting (Frequency Distribution)
    sorted_counts = np.sort(counts)[::-1]
    
    # 3. Coverage Analysis
    total_samples = len(labels)
    cumulative_sum = np.cumsum(sorted_counts)
    cumulative_coverage = cumulative_sum / total_samples
    
    # Find how many clusters cover 90% of data
    n_90_percent = np.argmax(cumulative_coverage >= 0.90) + 1
    
    return {
        "k": k,
        "msd_train": msd_train,
        "msd_val": msd_val,
        "n_90_percent": int(n_90_percent),
        "counts": counts, # Keep unsorted for potential index matching, but we usually plot sorted
        "sorted_counts": sorted_counts,
        "cumulative_coverage": cumulative_coverage,
        "config_name": config_name
    }

def plot_distribution(k, sorted_counts, config_name, output_dir):
    plt.figure(figsize=(10, 6))
    plt.bar(range(len(sorted_counts)), sorted_counts, width=1.0)
    plt.title(f"Cluster Frequency (Sorted)\n{config_name} (K={k})")
    plt.xlabel("Cluster Rank")
    plt.ylabel("Sample Count")
    plt.grid(True, alpha=0.3)
    plt.savefig(output_dir / f"cluster_dist_k{k}_{config_name}.png")
    plt.close()

def plot_coverage(k, cumulative_coverage, n_90, config_name, output_dir):
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, len(cumulative_coverage)+1), cumulative_coverage, linewidth=2)
    plt.axhline(0.9, color='r', linestyle='--', label='90% Coverage')
    plt.axvline(n_90, color='r', linestyle=':', label=f'90% at Top {n_90}')
    plt.title(f"Cumulative Cluster Coverage\n{config_name} (K={k})")
    plt.xlabel("Number of Top Clusters")
    plt.ylabel("Cumulative Fraction of Data")
    plt.legend()
    plt.grid(True)
    plt.savefig(output_dir / f"coverage_k{k}_{config_name}.png")
    plt.close()

def main():
    print(f"--- Enhanced Clustering Analysis Sweep ---")
    print(f"Output: {CONFIG['output_dir']}")
    os.makedirs(CONFIG['output_dir'], exist_ok=True)
    
    # Setup Manifest & Feature Dim
    manifest = load_manifest(CONFIG['data_root'])
    fps = manifest.get('fps', CONFIG['fps_default'])
    base_feature_dim = manifest.get('input_dim', 804)
    if 'total_channels' in manifest: base_feature_dim = manifest['total_channels']
    
    win_frames = int(CONFIG['window_size_sec'] * fps)
    stride_frames = int(CONFIG['stride_sec'] * fps)
    
    summary_results = []
    
    # --- OUTER LOOP: Pooling Strategy (Re-loads Data) ---
    for use_std in CONFIG['use_std_options']:
        print(f"\nExample: Pooling Mode: {'Mean+Std' if use_std else 'Mean Only'}")
        
        # 1. Collect Data using current pooling
        X_train = collect_buffer(CONFIG['shards_pattern'], CONFIG['max_windows_for_fit'], win_frames, stride_frames, base_feature_dim, use_std, "Train")
        X_val = collect_buffer(CONFIG['val_shards_pattern'], CONFIG['max_val_windows'], win_frames, stride_frames, base_feature_dim, use_std, "Val")
        
        if X_train is None:
            print("❌ Skipping: No Train Data")
            continue
        if X_val is None: X_val = X_train # Fallback
            
        # 2. Fit Scaler
        print("  Fitting Scaler...")
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)
        
        # --- MIDDLE LOOP: PCA Strategy ---
        for pca_dim in CONFIG['pca_components_options']:
            print(f"  Example: Running PCA (Dim={pca_dim})...")
            
            # Check if PCA dim is valid for feature dim
            if pca_dim > X_train_scaled.shape[1]:
                print(f"    Skipping PCA={pca_dim} (Input Dim {X_train_scaled.shape[1]} < PCA Dim)")
                continue

            pca = PCA(n_components=pca_dim, random_state=CONFIG['seed'])
            X_train_pca = pca.fit_transform(X_train_scaled)
            X_val_pca = pca.transform(X_val_scaled)
            
            explained_var_sum = np.sum(pca.explained_variance_ratio_)
            print(f"    explained_variance={explained_var_sum:.4f}")
            
            # --- INNER LOOP: KMeans Sweep ---
            k_metrics = []
            
            # config_name for filenames
            std_str = "std" if use_std else "mean"
            config_label = f"{std_str}_pca{pca_dim}"
            
            print(f"    Running KMeans Sweep over {CONFIG['k_values']}...")
            
            # Parallel loop over K
            k_results = Parallel(n_jobs=CONFIG['n_jobs'])(
                delayed(fit_evaluate_k)(k, X_train_pca, X_val_pca, CONFIG['partial_fit_batch'], CONFIG['seed'], config_label)
                for k in CONFIG['k_values']
            )
            k_results.sort(key=lambda x: x['k'])
            
            # Store & Plot Results
            ks = []
            msds_train = []
            msds_val = []
            
            for res in k_results:
                k = res['k']
                ks.append(k)
                msds_train.append(res['msd_train'])
                msds_val.append(res['msd_val'])
                
                # Append to Summary CSV
                summary_results.append({
                    "use_std": use_std,
                    "pca_dim": pca_dim,
                    "k": k,
                    "explained_variance": explained_var_sum,
                    "msd_train": res['msd_train'],
                    "msd_val": res['msd_val'],
                    "n_90_percent_coverage": res['n_90_percent']
                })
                
                # Plot Distribution & Coverage (Per K, Per Config)
                plot_distribution(k, res['sorted_counts'], config_label, Path(CONFIG['output_dir']))
                plot_coverage(k, res['cumulative_coverage'], res['n_90_percent'], config_label, Path(CONFIG['output_dir']))
                
            # Plot Elbow Curve for this (Std, PCA) grouping
            plt.figure(figsize=(8, 5))
            plt.plot(ks, msds_train, marker='o', label='Train MSD')
            plt.plot(ks, msds_val, marker='x', linestyle='--', label='Val MSD')
            plt.title(f"Elbow Curve: {config_label}\nVar={explained_var_sum:.3f}")
            plt.xlabel("K")
            plt.ylabel("MSD")
            plt.legend()
            plt.grid(True)
            plt.savefig(Path(CONFIG['output_dir']) / f"elbow_curve_{config_label}.png")
            plt.close()

    # --- SAVE SUMMARY ---
    df_summary = pd.DataFrame(summary_results)
    summary_path = Path(CONFIG['output_dir']) / "clustering_summary.csv"
    df_summary.to_csv(summary_path, index=False)
    print(f"\n✅ Analysis Complete. Summary saved to {summary_path}")
    print(df_summary.to_string())

if __name__ == "__main__":
    main()
