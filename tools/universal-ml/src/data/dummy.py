import torch
from torch.utils.data import DataLoader, TensorDataset
from data.base import BaseDataProvider

class DummyDataProvider(BaseDataProvider):
    """
    Generates random data for testing the pipeline.
    Task: Learn y = 2x
    """
    def __init__(self, config: dict):
        super().__init__(config)
        self.size = config.get('data', {}).get('size', 100)
        self.batch_size = config.get('data', {}).get('batch_size', 16)
        
    def _generate_data(self, n):
        X = torch.randn(n, 1)
        y = 2 * X + 0.1 * torch.randn(n, 1) # y = 2x + noise
        return TensorDataset(X, y)

    def get_train_loader(self) -> DataLoader:
        ds = self._generate_data(self.size)
        return DataLoader(ds, batch_size=self.batch_size, shuffle=True)

    def get_val_loader(self) -> DataLoader:
        ds = self._generate_data(self.size // 5)
        return DataLoader(ds, batch_size=self.batch_size)

    def get_test_loader(self) -> DataLoader:
        return None
