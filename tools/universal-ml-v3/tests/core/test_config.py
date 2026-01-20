import os
import pytest
from src.core.config import AppConfig, TrainingConfig
from pydantic import ValidationError

def test_load_defaults():
    """Test loading the default configuration file."""
    config_path = "config/defaults.yaml"
    assert os.path.exists(config_path), "defaults.yaml not found"
    
    config = AppConfig.load(config_path)
    assert config.project_name == "universal-ml-v3"
    assert config.training.lr == 0.001
    assert config.training.batch_size == 32

def test_cli_override():
    """Test overriding values via CLI-like list."""
    config_path = "config/defaults.yaml"
    overrides = ["training.lr=0.05", "training.epochs=100"]
    
    config = AppConfig.load(config_path, overrides=overrides)
    assert config.training.lr == 0.05
    assert config.training.epochs == 100

def test_validation_error():
    """Test that pydantic validation works (e.g. negative LR)."""
    config_path = "config/defaults.yaml"
    overrides = ["training.lr=-0.1"]
    
    with pytest.raises(ValidationError):
        AppConfig.load(config_path, overrides=overrides)

def test_partial_config():
    """Test that we can partial config."""
    # This checks if we can initiate TrainingConfig standalone
    conf = TrainingConfig(lr=0.5)
    assert conf.lr == 0.5
