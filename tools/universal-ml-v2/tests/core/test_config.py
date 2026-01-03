import os
import pytest
from omegaconf import OmegaConf
from pydantic import BaseModel
from src.core.config_parser import ConfigParser

# --- Mock Schema ---
class InnerConfig(BaseModel):
    val: int

class MockConfig(BaseModel):
    name: str
    nested: InnerConfig

def test_config_load_and_override(tmp_path):
    # 1. Create a dummy yaml
    cfg_file = tmp_path / "test.yaml"
    cfg_content = """
    name: "default"
    nested:
      val: 10
    """
    cfg_file.write_text(cfg_content)
    
    # 2. Load with override
    cfg = ConfigParser.load(str(cfg_file), overrides=["nested.val=99", "name=overridden"])
    
    assert cfg.name == "overridden"
    assert cfg.nested.val == 99

def test_config_validation_success(tmp_path):
    cfg_file = tmp_path / "test.yaml"
    cfg_file.write_text("name: valid\nnested:\n  val: 5")
    
    cfg = ConfigParser.load(str(cfg_file))
    validated = ConfigParser.validate(cfg, MockConfig)
    
    assert isinstance(validated, MockConfig)
    assert validated.nested.val == 5

def test_config_validation_failure(tmp_path):
    cfg_file = tmp_path / "test.yaml"
    cfg_file.write_text("name: invalid\nnested:\n  val: 'not_an_int'")
    
    cfg = ConfigParser.load(str(cfg_file))
    
    with pytest.raises(ValueError) as exc:
        ConfigParser.validate(cfg, MockConfig)
    
    assert "validation error" in str(exc.value).lower()
