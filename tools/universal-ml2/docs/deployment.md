# Deployment & Inference

This guide explains how to take a trained model from `experiments/` and use it for prediction or export it for production.

## 1. The Artifact Store

We do not just save weights. A valid run folder contains:
*   `checkpoints/last.pt`: Weights + Optimizer state.
*   `artifacts/config_resolved.yaml`: The EXACT config used (with all Defaults and CLI overrides applied).
*   `artifacts/tokenizer.json`: The specific vocabulary used.
*   `artifacts/preprocessor_state.json`: Scaling statistics (Mean/Std).

**Rule**: Always load from `artifacts/`, never from the local source `configs/`. This ensures reproducibility even if you change the project defaults later.

## 2. Using the `Predictor` (Python API)

The `Predictor` class wraps the complexity of loading config, building the model, and restoring state.

```python
from src.inference.predictor import Predictor

# 1. Initialize (Loads Config & Weights)
predictor = Predictor(
    run_dir="experiments/my_run_id",
    checkpoint_name="best_bleu.pt" # Defaults to last.pt
)

# 2. Predict
# Input: Matches your Dataset __getitem__ schema (e.g., numpy array)
data = {"data": my_numpy_array} 

result = predictor.predict(data)
print(f"Prediction: {result}")
```

## 3. Exporting to ONNX

We provide a `ModelExporter` toolkit to convert PyTorch dynamic graphs to static ONNX graphs.

### The Dictionary Output Problem
Our models return `Dict[str, Tensor]`. ONNX Standard/C++ runtimes prefer Tuples/Vectors.
*   **Solution**: `src.inference.export.ModelExporter` automatically wraps your model in a `ONNXWrapper` that unpacks `{"out": x}` to `(x,)`.

### Usage

```python
import torch
from src.inference.predictor import Predictor
from src.inference.export import ModelExporter

# 1. Load Model
predictor = Predictor("experiments/my_run_id")
model = predictor.model

# 2. Define Dummy Input
# Must match input shape exactly (Batch=1)
dummy_input = {"x": torch.randn(1, 100, 64)} 

# 3. Export
exporter = ModelExporter(model)
exporter.export_onnx(
    dummy_input=dummy_input,
    save_path="model.onnx",
    output_keys=["out"] # Which keys from the dict to keep
)
```

## 4. Production Constraints

*   **Custom Layers**: If you use custom CUDA kernels or un-exportable PyTorch ops, ONNX export will fail. Stick to standard `torch.nn` modules for maximum portability.
*   **Dynamic Axes**: By default, we export with fixed batch size 1. If you need dynamic batching, modify `export_onnx` to specify `dynamic_axes`.
