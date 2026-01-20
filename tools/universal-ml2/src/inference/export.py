import torch
import torch.nn as nn
import warnings
from typing import List

class ONNXWrapper(nn.Module):
    """
    Wraps a model that returns a dictionary, returning a tuple instead.
    """
    def __init__(self, model, output_keys: List[str]):
        super().__init__()
        self.model = model
        self.output_keys = output_keys

    def forward(self, *args, **kwargs):
        out = self.model(*args, **kwargs)
        if isinstance(out, dict):
            return tuple(out[k] for k in self.output_keys)
        return (out,)

class ModelExporter:
    def __init__(self, model):
        self.model = model

    def export_onnx(self, dummy_input, save_path, output_keys: List[str]):
        """
        Exports model to ONNX.
        """
        # Wrap
        wrapped_model = ONNXWrapper(self.model, output_keys)
        wrapped_model.eval()
        
        # Suppress internal ONNX warnings
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=DeprecationWarning)
            torch.onnx.export(
                wrapped_model,
                dummy_input,
                save_path,
                opset_version=11,
                do_constant_folding=True,
                input_names=['input'],
                output_names=output_keys
            )
