import torch
import torch.nn as nn
from typing import Optional, Dict
import os
import logging

logger = logging.getLogger(__name__)

class ModelExporter:
    """
    Utilities to export PyTorch models to optimized formats like ONNX.
    """
    def __init__(self):
        pass

    def to_onnx(
        self, 
        model: nn.Module, 
        dummy_input: torch.Tensor, 
        output_path: str, 
        opset_version: int = 11,
        input_names: Optional[list] = None,
        output_names: Optional[list] = None
    ):
        """
        Trace the model and export to ONNX.
        Configures dynamic axes for batch_size (dim 0) and time (dim 1).
        """
        model.eval()
        
        input_names = input_names or ["input"]
        output_names = output_names or ["output"]
        
        # Configure dynamic axes
        # Format: { 'name': {dim_idx: 'dim_name'} }
        dynamic_axes = {
            input_names[0]: {0: "batch_size", 1: "time"},
            output_names[0]: {0: "batch_size"}
        }
        
        try:
            torch.onnx.export(
                model,
                dummy_input,
                output_path,
                export_params=True,
                opset_version=opset_version,
                do_constant_folding=True,
                input_names=input_names,
                output_names=output_names,
                dynamic_axes=dynamic_axes
            )
            logger.info(f"Model successfully exported to ONNX at {output_path}")
        except Exception as e:
            logger.error(f"ONNX export failed: {e}")
            raise e
