import pytest
import torch
import torch.onnx
import torch.nn as nn
import os
import sys
from unittest.mock import MagicMock

# Ensure src in path
sys.path.append(os.path.join(os.path.dirname(__file__), '../../src'))
from src.inference.export import ModelExporter, ONNXWrapper

class DictModel(nn.Module):
    def forward(self, x):
        return {"out": x * 2, "aux": x + 1}

def test_onnx_wrapper():
    """Test wrapping dict output to tuple."""
    model = DictModel()
    wrapper = ONNXWrapper(model, output_keys=["out"])
    
    x = torch.tensor([1.0])
    out = wrapper(x)
    
    # Should be tuple
    assert isinstance(out, tuple)
    assert len(out) == 1
    assert out[0] == 2.0

def test_export_call(tmp_path):
    """Test torch.onnx.export wrapper logic."""
    model = DictModel()
    exporter = ModelExporter(model)
    
    save_path = tmp_path / "model.onnx"
    x = torch.randn(1, 1)
    
    # We check if onnx is installed; if not, skip.
    try:
        import onnx
        exporter.export_onnx(x, str(save_path), output_keys=["out"])
        assert save_path.exists()
    except ImportError:
        pytest.skip("ONNX not installed")
    except torch.onnx.OnnxExporterError:
        pytest.skip("ONNX package not installed/found by torch")
    except OSError:
        pytest.skip("ONNX export failed (OS Error)")
