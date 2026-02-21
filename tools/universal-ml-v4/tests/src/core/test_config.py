
import pytest
import os
import tempfile
import json
from src.core.config import load_config, export_schema, Config
from pydantic import ValidationError

# Create a temporary config file for testing
@pytest.fixture
def temp_config_file():
    content = """
    system:
        root: "/tmp"
        num_workers: 4
    data:
        train_path: "${system.root}/train.arrow"
        val_path: "${system.root}/val.arrow"
    training:
        lr: 0.01
    """
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        f.write(content)
        path = f.name
    yield path
    os.remove(path)

def test_load_valid_yaml(temp_config_file):
    """
    Load a valid YAML file.
    Expect: Success. Config object populated.
    """
    config = load_config(temp_config_file)
    assert isinstance(config, Config)
    assert config.training.lr == 0.01
    assert config.system.num_workers == 4

def test_nested_override(temp_config_file):
    """
    Override `training.lr=0.05` via CLI.
    Expect: Deeply nested value is updated correctly.
    """
    overrides = ["training.lr=0.05"]
    config = load_config(temp_config_file, overrides)
    assert config.training.lr == 0.05

def test_variable_interpolation(temp_config_file):
    """
    Config has `root: /tmp` and `train_path: ${system.root}/train.arrow`. Load it.
    Expect: `train_path` resolves to `/tmp/train.arrow`.
    """
    config = load_config(temp_config_file)
    # Note: OmegaConf resolution happens at access time or can be resolved.
    # Our load_config should resolve it.
    assert config.data.train_path == "/tmp/train.arrow"
    assert config.data.val_path == "/tmp/val.arrow"

def test_validation_error(temp_config_file):
    """
    Load config with string where int is expected (e.g., `num_workers: 'fast'`).
    Expect: Raise Pydantic ValidationError.
    """
    # Override with invalid type
    overrides = ["system.num_workers=fast"]
    with pytest.raises(ValidationError):
        load_config(temp_config_file, overrides)

def test_missing_required_field():
    """
    Load config missing a required field (e.g. create empty file).
    Expect: Raise ValidationError.
    """
    with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
        f.write("{}") # Empty config
        path = f.name
    
    try:
        with pytest.raises(ValidationError):
            load_config(path)
    finally:
        os.remove(path)



def test_strict_validation(temp_config_file):
    """
    Test bounds checking (e.g. lr > 0).
    """
    # Negative LR should fail
    overrides = ["training.lr=-0.1"]
    with pytest.raises(ValidationError):
        load_config(temp_config_file, overrides)
        
    # Zero num_workers is allowed (main thread)
    # But let's say we enforce batch_size > 0
    overrides = ["data.batch_size=0"]
    with pytest.raises(ValidationError):
        load_config(temp_config_file, overrides)

def test_export_json_schema():
    """
    Call export_schema().
    Expect: Valid JSON file created at output path.
    """
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        output_path = f.name
    
    try:
        export_schema(output_path)
        assert os.path.exists(output_path)
        with open(output_path, 'r') as f:
            schema = json.load(f)
        assert "properties" in schema
        assert "system" in schema["properties"]
    finally:
        if os.path.exists(output_path):
            os.remove(output_path)
