# Universal ML Framework

A modular, configuration-driven Machine Learning framework designed for reproducibility and scalability.

## Features
-   **Modular Architecture**: Clean separation of Data, Model, and Engine.
-   **Configuration System**: Flexible YAML-based config with CLI overrides (OmegaConf).
-   **Advanced Logging**: Real-time TensorBoard metrics.
    ```bash
    # Run from project root
    tensorboard --logdir tools/universal-ml/reports/runs
    ```
-   **Metrics**: Tracks Loss, WER (Word Error Rate), and BLEU scores.
-   **Reporting**: Auto-generated HTML reports for individual runs and batch sweeps.
-   **Optimization**: Automatic Mixed Precision (AMP) and optimized DataLoaders.
-   **Portability**: Supports loading data from local folders or Zip archives.

## Data Input Format

The models are trained on **Landmark Sequences**. Instead of raw video pixels, we feed the model the 3D coordinates of keypoints on the hands, face, and body.

**Input Tensor Shape**: `(Batch_Size, Time_Steps, Features)`
-   **Time_Steps**: The number of frames in the video clip.
-   **Features**: 1629 values per frame. This represents flattened `(x, y, z)` coordinates for 543 landmarks (Hands + Face + Pose).

**Example**:
Imagine a single frame where the user is signing 'A'. The input for that frame looks like a long list of numbers:
```python
[
  0.5, 0.2, 0.0,  # Nose (x, y, z)
  0.4, 0.3, 0.1,  # Left Eye
  ...,
  0.8, 0.5, 0.2   # Right Wrist
]
```
The model learns how these coordinates move over time to predict the sequence of characters (e.g., "h-e-l-l-o").

## Deep Dive: Data Pipeline

You asked about the specific data format and potential issues. Here is exactly what is happening under the hood:

### 1. Input Dimensions & Features
-   **Landmarks**: We are currently using **543 landmarks** per frame.
    -   **Face**: 468 points (This is very dense; likely contains redundant information).
    -   **Pose**: 33 points (Body outline).
    -   **Hands**: 21 points each (Left & Right).
-   **Total Features**: $543 \times 3 (x, y, z) = 1629$ floats per frame.
-   **Missing Data**: If a hand is missing in a frame, it is filled with `0.0`.

### 2. Time & Normalization
-   **Variable Length**: We do **NOT** squash every video to a fixed number of frames (e.g., 100 frames).
    -   A short word might be 30 frames.

## Quick Start

### 1. Install Dependencies
```bash
python -m venv .venv
.venv/Scripts/pip install -e .
```

### 2. Run Pre-training (MAE)
```bash
# Run with debug config (1 epoch, 1 batch)
python tools/universal-ml/src/main.py --config tools/universal-ml/config/asl_pretrain.yaml --debug
```

### 3. Run Fine-tuning (CTC)
```bash
# Update the pretrained_checkpoint path in asl_finetune.yaml first!
python tools/universal-ml/src/main.py --config tools/universal-ml/config/asl_finetune.yaml --debug
```

### 4. Run a Batch Sweep
```bash
# Run multiple experiments defined in a config
python tools/universal-ml/src/sweep.py --config config/sweep_debug.yaml
```

## Documentation
-   **[Walkthrough](walkthrough.md)**: Detailed setup, configuration guide, and ASL pipeline tutorial.
-   **[Implementation Plan](plan.md)**: Original design document.

## Project Structure
-   `src/core`: Training engine and state management.
-   `src/data`: Data providers (ASL, Dummy).
-   `src/models`: Model adapters and architectures (TCN, LSTM).
-   `src/utils`: Logging, config, and reporting utilities.
