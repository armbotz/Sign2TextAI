import pytest
import torch
import torch.nn as nn
import os
import tempfile
from src.inference.export import ModelExporter

try:
    import onnx
    ONNX_AVAILABLE = True
except ImportError:
    ONNX_AVAILABLE = False

class SimpleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.l = nn.Linear(3, 10)
    def forward(self, x):
        return self.l(x)

@pytest.mark.skipif(not ONNX_AVAILABLE, reason="onnx package not installed")
def test_export_onnx():
    """
    Export model.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = os.path.join(tmpdir, "model.onnx")
        model = SimpleModel()
        exporter = ModelExporter()
        
        dummy_input = torch.randn(1, 5, 10, 3)
        exporter.to_onnx(model, dummy_input, output_path)
        
        assert os.path.exists(output_path)
        assert os.path.getsize(output_path) > 0
