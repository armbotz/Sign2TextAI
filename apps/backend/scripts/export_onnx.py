import os
import torch
import numpy as np
from new_Inference import load_ckpt

def main():
    checkpoint_path = "checkpoint/popsign_aslcitizen_semlex6_gcn_big/best_model.pt"
    onnx_path = "checkpoint/popsign_aslcitizen_semlex6_gcn_big/model.onnx"
    
    device = torch.device("cpu")
    print("Loading model...")
    model, l2i, cfg = load_ckpt(checkpoint_path, device)
    model.eval()
    
    B = 2
    T = 64
    FLAT_DIM = 133 * 7
    
    dummy_x = torch.randn(B, T, FLAT_DIM, dtype=torch.float32)
    dummy_mask = torch.ones(B, T, dtype=torch.bool)
    
    print("Exporting to ONNX...")
    
    # Define dynamic shapes using the modern PyTorch 2.x dynamo export way
    batch = torch.export.Dim("batch", min=1)
    time = torch.export.Dim("time", min=1)
    
    dynamic_shapes = {
        "x": {0: batch, 1: time},
        "mask": {0: batch, 1: time}
    }
    
    torch.onnx.export(
        model,
        (dummy_x, dummy_mask),
        onnx_path,
        input_names=["features", "mask"],
        output_names=["logits"],
        dynamic_shapes=dynamic_shapes,
        opset_version=17,
        do_constant_folding=True,
        dynamo=True,
    )
    print("ONNX export completed successfully at:", onnx_path)

if __name__ == "__main__":
    main()
