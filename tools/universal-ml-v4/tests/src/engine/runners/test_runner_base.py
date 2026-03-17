import pytest
import torch
import torch.nn as nn
import os
import tempfile
from src.engine.runners.deep_learning import DeepLearningRunner

class MockLoader:
    def __init__(self, n=2, constant_batch=False):
        self.n = n
        self.constant_batch = constant_batch
        if constant_batch:
            self.batch = {
                "keypoints": torch.randn(2, 5, 86, 3),
                "tokens": torch.tensor([1, 2]),
                "text": ["a", "b"]
            }
            
    def __len__(self):
        return self.n
        
    def __iter__(self):
        for _ in range(self.n):
            if self.constant_batch:
                yield self.batch
            else:
                yield {
                    "keypoints": torch.randn(2, 5, 86, 3), # B, T, V, C
                    "tokens": torch.randint(0, 10, (2,)),
                    "text": ["a", "b"]
                }

def test_one_step_training():
    """
    Run the runner for 1 epoch with mock data.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        config = {
            "run_dir": tmpdir,
            "model": {
                "layers": [
                    {"type": "STGCNBlock", "in_dim": 3, "out_dim": 16},
                    {"type": "LinearBlock", "in_dim": "auto", "out_dim": 10}
                ]
            },
            "data": {
                "input_shape": [2, 5, 86, 3]
            },
            "training": {
                "lr": 1e-3,
                "epochs": 1,
                "use_amp": False
            },
            "logging": {"use_tensorboard": False},
            "checkpointing": {}
        }
        
        runner = DeepLearningRunner(config, device='cpu')
        loader = MockLoader()
        
        # This will run 1 epoch
        runner.run(train_loader=loader, val_loader=loader)
        
        assert runner.current_epoch == 0
        assert runner.global_step == 2 # 2 batches
        
        # Check if checkpoints created
        assert os.path.exists(os.path.join(tmpdir, "checkpoints", "last.ckpt"))

def test_batch_overfit():
    """
    Train on a single batch for 100 epochs. Loss should decrease to near zero.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        config = {
            "run_dir": tmpdir,
            "model": {
                "layers": [
                    {"type": "LinearBlock", "in_dim": 3, "out_dim": 16},
                    {"type": "LinearBlock", "in_dim": "auto", "out_dim": 10}
                ]
            },
            "data": {
                "input_shape": [2, 5, 86, 3]
            },
            "training": {
                "lr": 1.0, 
                "epochs": 100,
                "use_amp": False
            },
            "logging": {"use_tensorboard": False},
            "checkpointing": {}
        }
        
        runner = DeepLearningRunner(config, device='cpu')
        loader = MockLoader(n=1, constant_batch=True)
        batch = next(iter(loader))
        
        # Get initial loss
        runner.model.eval()
        with torch.no_grad():
            kp = batch["keypoints"]
            targets = batch["tokens"]
            preds = runner.model(kp)
            if preds.dim() == 4: preds = torch.mean(preds, dim=[1, 2])
            initial_loss = runner.loss_fn(preds, targets).item()
            
        # Run training
        runner.run(train_loader=loader)
        
        # Get final loss
        runner.model.eval()
        with torch.no_grad():
            preds = runner.model(kp)
            if preds.dim() == 4: preds = torch.mean(preds, dim=[1, 2])
            final_loss = runner.loss_fn(preds, targets).item()
            
        assert final_loss < initial_loss
        assert final_loss < 0.1
