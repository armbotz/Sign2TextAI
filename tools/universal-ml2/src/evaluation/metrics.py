import torch
import numpy as np
import math

class Metric:
    def __init__(self, name):
        self.name = name
        self.reset()
        
    def reset(self):
        raise NotImplementedError
        
    def update(self, preds, targets):
        raise NotImplementedError
        
    def compute(self):
        raise NotImplementedError

class RMSE(Metric):
    def __init__(self):
        super().__init__("rmse")
        
    def reset(self):
        self.sum_sq_err = 0.0
        self.count = 0
        
    def update(self, preds, targets):
        """
        preds: (Batch, ...)
        targets: (Batch, ...)
        """
        err = preds - targets
        sq_err = torch.sum(err ** 2)
        self.sum_sq_err += sq_err.item()
        self.count += preds.numel()
        
    def compute(self):
        if self.count == 0: return 0.0
        return math.sqrt(self.sum_sq_err / self.count)

class BLEU(Metric):
    """
    Placeholder for BLEU. 
    Real implementation would use sacrebleu or torchmetrics.
    For Phase 4 verified MVP, we stick to simple interface.
    """
    def __init__(self):
        super().__init__("bleu")
        
    def reset(self):
        self.refs = []
        self.hyps = []
        
    def update(self, preds, targets):
        """
        preds: List of strings
        targets: List of strings
        """
        # In MVP, this might mock
        pass
        
    def compute(self):
        return 0.0 # Mock
