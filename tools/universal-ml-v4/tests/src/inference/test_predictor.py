import pytest
import torch
import torch.nn as nn
import os
import tempfile
from src.inference.predictor import InferencePredictor
from src.model.builder import ModelBuilder

def test_load_checkpoint_and_predict():
    """
    Load dummy checkpoint and predict.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = os.path.join(tmpdir, "model.pt")
        
        # Define config that ModelBuilder can use
        config = {
            "model": {
                "layers": [
                    {"type": "LinearBlock", "in_dim": 3, "out_dim": 10}
                ]
            },
            "data": {
                "input_shape": [1, 5, 10, 3],
                "tokenizer_name": "hf-internal-testing/tiny-random-gpt2"
            }
        }
        
        # Build the actual model structure using the builder
        builder = ModelBuilder()
        model = builder.build_model(config["model"], input_shape=(1, 5, 10, 3))
        
        torch.save({
            "config": config,
            "state_dict": model.state_dict()
        }, ckpt_path)
        
        predictor = InferencePredictor(ckpt_path, device='cpu')
        
        # Predict (Batch of 1)
        raw_inputs = [{"keypoints": torch.randn(5, 10, 3)}]
        results = predictor.predict_batch(raw_inputs)
        
        assert len(results) == 1
        assert isinstance(results[0], str)

def test_empty_batch_predictor():
    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_path = os.path.join(tmpdir, "model.pt")
        config = {
            "model": {"layers": [{"type": "LinearBlock", "in_dim": 3, "out_dim": 10}]},
            "data": {"input_shape": [1, 5, 10, 3]}
        }
        builder = ModelBuilder()
        model = builder.build_model(config["model"], input_shape=(1, 5, 10, 3))
        
        torch.save({"config": config, "state_dict": model.state_dict()}, ckpt_path)
        
        predictor = InferencePredictor(ckpt_path, device='cpu')
        assert predictor.predict_batch([]) == []
