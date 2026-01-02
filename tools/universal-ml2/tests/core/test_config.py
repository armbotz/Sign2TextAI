import pytest
import os
import sys
from omegaconf import OmegaConf, DictConfig
from pydantic import BaseModel

# Ensure src is in path
sys.path.append(os.path.join(os.path.dirname(__file__), '../../src'))
from src.core.config_parser import ConfigParser

def test_merge_configs(tmp_path):
    """Test merging default and experiment configs."""
    base_yaml = """
    data:
        root: "/data"
        batch_size: 32
    """
    exp_yaml = """
    data:
        batch_size: 64
    """
    
    base_file = tmp_path / "base.yaml"
    exp_file = tmp_path / "exp.yaml"
    base_file.write_text(base_yaml)
    exp_file.write_text(exp_yaml)
    
    config = ConfigParser.merge(str(base_file), str(exp_file))
    
    assert config.data.root == "/data"
    assert config.data.batch_size == 64

def test_interpolation(tmp_path):
    """Test OmegaConf interpolation."""
    yaml_content = """
    data:
        root: "/datasets"
        train_path: "${data.root}/train"
    """
    f = tmp_path / "config.yaml"
    f.write_text(yaml_content)
    
    config = ConfigParser.merge(str(f))
    assert config.data.train_path == "/datasets/train"

def test_cli_overrides(tmp_path):
    """Test overriding values via CLI args."""
    yaml_content = """
    training:
        lr: 0.001
        epochs: 10
    """
    f = tmp_path / "config.yaml"
    f.write_text(yaml_content)
    
    # Simulate CLI args: ["training.lr=0.01", "training.epochs=20"]
    overrides = ["training.lr=0.01", "training.epochs=20"]
    
    config = ConfigParser.merge(str(f), cli_args=overrides)
    
    assert config.training.lr == 0.01
    assert config.training.epochs == 20

def test_pydantic_validation():
    """Test validation against a Pydantic schema."""
    class DataConfig(BaseModel):
        batch_size: int
        path: str

    class AppConfig(BaseModel):
        data: DataConfig
        debug: bool

    valid_conf = OmegaConf.create({"data": {"batch_size": 16, "path": "/tmp"}, "debug": False})
    invalid_conf = OmegaConf.create({"data": {"batch_size": "lots", "path": "/tmp"}, "debug": False})
    
    # Clean config should pass
    validated = ConfigParser.validate(valid_conf, AppConfig)
    assert validated.data.batch_size == 16
    
    # Invalid type should raise
    with pytest.raises(Exception): # Pydantic ValidationError
        ConfigParser.validate(invalid_conf, AppConfig)
