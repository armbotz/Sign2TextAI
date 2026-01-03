import pytest
import os
import torch
from src.engine.checkpointer import Checkpointer

def test_checkpointer_save_load(tmp_path):
    ckpt = Checkpointer(str(tmp_path))
    state = {"model": torch.tensor([1.0])}
    
    ckpt.save(state, "tests_run.ckpt")
    
    assert os.path.exists(tmp_path / "tests_run.ckpt")
    
    loaded = ckpt.load(str(tmp_path / "tests_run.ckpt"), device="cpu")
    assert loaded["model"] == torch.tensor([1.0])

def test_checkpointer_best_copy(tmp_path):
    ckpt = Checkpointer(str(tmp_path))
    state = {"val": 1}
    
    ckpt.save(state, "epoch_1.ckpt", is_best=True, metric_name="wer")
    
    assert os.path.exists(tmp_path / "best_wer.ckpt")
