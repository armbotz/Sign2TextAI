import torch
import torch.nn as nn
import torch.optim as optim
from typing import Dict, Any
from models.base import BaseModelAdapter

class SimpleLinearModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(1, 1)
        
    def forward(self, x):
        return self.linear(x)

class DummyModelAdapter(BaseModelAdapter):
    """
    Wraps a simple linear regression model.
    """
    def __init__(self, config: dict, device: str = "cpu"):
        super().__init__(config, device)
        self.model = SimpleLinearModel().to(device)
        self.optimizer = optim.SGD(self.model.parameters(), lr=0.01)
        self.criterion = nn.MSELoss()
        
    def train_step(self, batch: Any, batch_idx: int = 0, accum_steps: int = 1) -> Dict[str, float]:
        self.model.train()
        X, y = batch
        X, y = X.to(self.device), y.to(self.device)
        
        self.optimizer.zero_grad()
        pred = self.model(X)
        loss = self.criterion(pred, y)
        loss.backward()
        self.optimizer.step()
        
        return {'loss': loss.item()}

    def val_step(self, batch: Any) -> Dict[str, float]:
        self.model.eval()
        X, y = batch
        X, y = X.to(self.device), y.to(self.device)
        
        with torch.no_grad():
            pred = self.model(X)
            loss = self.criterion(pred, y)
            
        return {'loss': loss.item()}

    def save(self, path: str):
        torch.save(self.model.state_dict(), path)

    def load(self, path: str):
        self.model.load_state_dict(torch.load(path))
