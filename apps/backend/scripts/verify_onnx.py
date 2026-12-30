import os
import numpy as np
import torch
import onnxruntime as ort
from new_Inference import load_ckpt

def main():
    checkpoint_path = "checkpoint/popsign_aslcitizen_semlex6_gcn_big/best_model.pt"
    onnx_path = "checkpoint/popsign_aslcitizen_semlex6_gcn_big/model.onnx"
    
    device = torch.device("cpu")
    print("Loading PyTorch model...")
    pytorch_model, l2i, cfg = load_ckpt(checkpoint_path, device)
    pytorch_model.eval()
    
    print("Loading ONNX model...")
    # Since the ONNX export generated model.onnx and model.onnx.data,
    # onnxruntime should be able to load model.onnx and automatically read model.onnx.data from the same folder.
    ort_session = ort.InferenceSession(onnx_path)
    
    # Let's test with multiple dynamic shape configurations
    test_shapes = [
        (2, 80),
        (1, 120),
        (3, 50),
    ]
    
    FLAT_DIM = 133 * 7
    np.random.seed(42)
    
    all_success = True
    for B, T in test_shapes:
        print(f"\nTesting shape: B={B}, T={T}")
        x_np = np.random.randn(B, T, FLAT_DIM).astype(np.float32)
        mask_np = np.ones((B, T), dtype=bool)
        
        # Run PyTorch
        x_torch = torch.from_numpy(x_np)
        mask_torch = torch.from_numpy(mask_np)
        
        with torch.no_grad():
            py_logits = pytorch_model(x_torch, mask_torch).numpy()
        
        # Run ONNX Runtime
        ort_inputs = {
            "features": x_np,
            "mask": mask_np
        }
        ort_outputs = ort_session.run(None, ort_inputs)
        onnx_logits = ort_outputs[0]
        
        print(f"PyTorch logits shape: {py_logits.shape}")
        print(f"ONNX logits shape: {onnx_logits.shape}")
        
        diff = np.abs(py_logits - onnx_logits)
        max_diff = np.max(diff)
        mean_diff = np.mean(diff)
        
        print(f"Max absolute difference: {max_diff:.6e}")
        print(f"Mean absolute difference: {mean_diff:.6e}")
        
        if max_diff < 1e-4:
            print("Status: SUCCESS")
        else:
            print("Status: FAILED")
            all_success = False
            
    if all_success:
        print("\nOverall verification: SUCCESS! All dynamic shapes evaluated correctly.")
    else:
        print("\nOverall verification: FAILED! One or more shape configurations failed.")

if __name__ == "__main__":
    main()
