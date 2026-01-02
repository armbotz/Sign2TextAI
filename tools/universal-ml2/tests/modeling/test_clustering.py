import pytest
import numpy as np
import os
import sys

# Ensure src in path
sys.path.append(os.path.join(os.path.dirname(__file__), '../../src'))
from src.modeling.models.clustering.kmeans import KMeans

def test_kmeans_wrapper(tmp_path):
    """Test KMeans fit, predict, and save/load."""
    # Data: (100, 10)
    X = np.random.randn(100, 10)
    
    # 1. Init
    kmeans = KMeans(n_clusters=3, batch_size=50)
    
    # 2. Fit (Partial)
    kmeans.fit(X)
    
    # 3. Predict
    labels = kmeans.predict(X)
    assert labels.shape == (100,)
    assert len(np.unique(labels)) <= 3
    
    # 4. Save
    save_path = tmp_path / "kmeans_model.pkl"
    kmeans.save(str(save_path))
    assert save_path.exists()
    
    # 5. Load
    new_kmeans = KMeans(n_clusters=3)
    new_kmeans.load(str(save_path))
    
    # 6. Verify consistency
    labels2 = new_kmeans.predict(X)
    assert np.all(labels == labels2)
