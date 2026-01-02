import joblib
import numpy as np
from sklearn.cluster import MiniBatchKMeans
import os

class KMeans:
    """
    Wrapper for Scikit-Learn MiniBatchKMeans.
    Exposes fit, predict, save, load to be compatible with Universal ML v2 Runner.
    """
    def __init__(self, n_clusters, batch_size=1024, **kwargs):
        self.model = MiniBatchKMeans(n_clusters=n_clusters, batch_size=batch_size, n_init="auto", **kwargs)

    def fit(self, X):
        """
        Partial fit or full fit?
        Runner usually calls fit on full dataset or chunks.
        MiniBatchKMeans supports partial_fit.
        """
        self.model.partial_fit(X)

    def predict(self, X):
        return self.model.predict(X)

    def save(self, path: str):
        joblib.dump(self.model, path)

    def load(self, path: str):
        self.model = joblib.load(path)
