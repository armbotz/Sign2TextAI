import pytest
import torch
import torch.nn as nn
import os
import sys
from unittest.mock import MagicMock, patch
from omegaconf import OmegaConf

# Ensure src in path
sys.path.append(os.path.join(os.path.dirname(__file__), '../../src'))
from src.inference.predictor import Predictor

def test_predictor_loading(tmp_path):
    """Test loading config from artifacts."""
    # Create fake artifacts
    (tmp_path / "artifacts").mkdir(parents=True, exist_ok=True)
    config_path = tmp_path / "artifacts" / "config_resolved.yaml"
    config_path.write_text("model: {type: 'dummy'}")
    
    (tmp_path / "checkpoints").mkdir(parents=True, exist_ok=True)
    ckpt_path = tmp_path / "checkpoints" / "last.pt"
    torch.save({"model_state_dict": {}}, ckpt_path)
    
    # Mock dependencies
    with patch("src.inference.predictor.build_model") as mock_build:
        mock_model = MagicMock()
        mock_model.eval.return_value = None
        mock_build.return_value = mock_model
        
        predictor = Predictor(run_dir=str(tmp_path))
        
        # Verify config loaded
        assert predictor.config.model.type == 'dummy'
        mock_model.load_state_dict.assert_called()

def test_predictor_forward(tmp_path):
    """Test prediction wrapper."""
    model = MagicMock()
    model.return_value = {"logits": torch.tensor([1.0])}
    
    # Predictor with mocked methods and injected config (avoid filesystem load)
    # We pass run_dir as tmp_path but bypass load with config={}
    
    # We also need to mock build_model because __init__ calls it immediately
    with patch("src.inference.predictor.build_model", return_value=model):
        
        # Setup checkpoint BEFORE init
        (tmp_path / "checkpoints").mkdir(parents=True, exist_ok=True)
        torch.save({"model_state_dict": {}}, tmp_path / "checkpoints" / "last.pt")
        
        predictor = Predictor(run_dir=str(tmp_path), config=OmegaConf.create({"model": {"type": "dummy"}}))
        
        predictor.task_adapter = MagicMock()
        predictor.task_adapter.prepare_inputs.return_value = {"x": 1}
        predictor.task_adapter.decode.return_value = "hello"
        
        out = predictor.predict({"data": 1})
        assert out == "hello"
