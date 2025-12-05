# Universal ML Framework Walkthrough

This guide details how to set up, configure, and run the **Universal ML Framework**. It is designed to be a self-contained reference for deploying the framework in new environments.

## 1. Project Overview

The framework is located in `tools/universal-ml/` and is designed to be modular and configuration-driven.

### Directory Structure
```
tools/universal-ml/
├── .venv/                 # Virtual Environment (Isolated)
├── config/                # Configuration Files (YAML)
├── reports/               # Output Directory (Logs, HTML Reports)
├── src/                   # Source Code
│   ├── core/              # Engine & State Management
│   ├── data/              # Data Providers
│   ├── models/            # Model Adapters & Architectures
│   └── main.py            # Entry Point
└── pyproject.toml         # Dependencies
```

## 2. Environment Setup

To set up the framework from scratch (e.g., on a new server):

1.  **Navigate to the Project Root**:
    ```bash
    cd /path/to/Sign2TextAI
    ```

2.  **Create Virtual Environment**:
    ```bash
    python -m venv tools/universal-ml/.venv
    ```

3.  **Install Dependencies**:
    *   **GPU (CUDA 11.8)**:
        ```bash
        tools/universal-ml/.venv/Scripts/pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
        ```
    *   **Core Packages**:
        ```bash
        tools/universal-ml/.venv/Scripts/pip install -e tools/universal-ml
        ```

## 3. Configuration Guide

The framework is controlled by YAML configuration files. You can define paths for data, logs, and model parameters here.

### Config Structure

```yaml
trainer:
  epochs: 10                  # Number of training epochs
  debug: false                # If true, runs 1 batch per epoch (Sanity Check)
  lr: 0.001                   # Learning Rate
  log_dir: reports/runs       # Where to store TensorBoard logs and Checkpoints

data:
  type: asl                   # Provider type: 'asl' or 'dummy'
  root: data                  # Path to the directory containing 'processed_data'
  split: train                # Data split prefix (e.g., 'train_data_*.parquet')
  batch_size: 32
  num_workers: 4

model:
  type: tcn                   # Architecture: 'tcn', 'lstm', or 'dummy'
  input_dim: 1629             # Feature dimension (ASL specific)
  hidden_dim: 256
  num_layers: 4
  dropout: 0.1
```

### Key Configuration Notes
-   **`data.root`**: This can be:
    -   A **Directory** containing `processed_data/` (e.g., `/mnt/storage/asl`).
    -   A **Zip File** containing the data (e.g., `/mnt/storage/asl_data.zip`). The framework will automatically unzip it to a cache directory.
-   **`trainer.log_dir`**: Directory for outputs. Can be an absolute path (e.g., `/tmp/logs`) or relative to the execution directory.

## 4. Step-by-Step: ASL Pipeline Setup

Follow these steps to train an ASL model from zero.

### Step 1: Prepare Data
Ensure your ASL Parquet shards are available. The framework expects the following structure:
```
/path/to/your/data/
└── processed_data/
    ├── train_data_0001.parquet
    ├── train_data_0002.parquet
    └── ...
```

### Step 2: Create Configuration
We now have two configurations for the two-phase training.

**Pre-training (MAE)**: `tools/universal-ml/config/asl_pretrain.yaml`
- Learns physics/kinematics by reconstructing masked frames.
- Loss: MSE.

**Fine-tuning (Translation)**: `tools/universal-ml/config/asl_finetune.yaml`
- Learns to translate ASL to English.
- Loss: CTC.
- **Important**: You must set `model.pretrained_checkpoint` to the path of your best pre-trained model.

### Step 3: Run Training

**Phase 1: Pre-training**
```bash
python tools/universal-ml/src/main.py --config tools/universal-ml/config/asl_pretrain.yaml
```

**Phase 2: Fine-tuning**
1. Find your best model: `tools/universal-ml/reports/runs/asl_pretrain_.../models/best_model.ckpt`
2. Edit `tools/universal-ml/config/asl_finetune.yaml` and update `pretrained_checkpoint`.
3. Run:
```bash
python tools/universal-ml/src/main.py --config tools/universal-ml/config/asl_finetune.yaml
```

### Step 4: Monitor Progress
1.  **Console**: You will see a progress bar and loss metrics.
2.  **TensorBoard**:
    ```bash
    tensorboard --logdir tools/universal-ml/reports/runs
    ```
3.  **HTML Report**: After training, open `tools/universal-ml/reports/runs/run_<timestamp>/report.html`.

## 5. Advanced Usage

### Debug Mode
To quickly verify your config without waiting for training:
```bash
python tools/universal-ml/src/main.py --config ... --debug
```

### Overriding Configs via CLI
You can change parameters on the fly without editing the YAML file:
```bash
# Change batch size and learning rate
python tools/universal-ml/src/main.py --config ... "data.batch_size=64" "trainer.lr=0.0005"
```

### Checkpoints
Models are saved in `log_dir/run_<timestamp>/models/`:
-   `best_model.ckpt`: Model with the lowest validation loss.
-   `last_model.ckpt`: Model state at the end of the last epoch.

## 6. Batch Testing (Sweeps)

To compare multiple architectures or hyperparameters, use the **Sweep Runner**.

1.  **Create a Sweep Config** (e.g., `config/my_sweep.yaml`):
    ```yaml
    sweep:
      name: "architecture_search"
      base_config: "tools/universal-ml/config/asl_debug.yaml"
      
      experiments:
        - name: "tcn_baseline"
          overrides:
            - "model.type=tcn"
            - "model.hidden_dim=256"
            
        - name: "lstm_baseline"
          overrides:
            - "model.type=lstm"
            - "model.hidden_dim=256"
    ```

2.  **Run the Sweep**:
    ```bash
    python tools/universal-ml/src/sweep.py --config config/my_sweep.yaml
    ```

3.  **View Results**:
    A consolidated HTML report will be generated in `reports/sweeps/`.
    -   **Leaderboard**: Top 10 experiments sorted by validation loss.
    -   **Details**: Full table with hyperparameters, duration, and log paths.

## 7. Hardware & Optimization Guide

### Local Machine (Consumer GPU)
*   **Hardware**: NVIDIA RTX 3060/4070 (8-12GB VRAM).
*   **Config Tips**:
    *   `data.batch_size`: Keep it moderate (16-32) to avoid OOM.
    *   `data.num_workers`: Set to 0 or 2 on Windows to avoid overhead.
    *   `training.amp`: **Enable this!** (`true`) to save VRAM and speed up training.

### Server (High-End CPU + A100)
*   **Hardware**: 128 CPU Cores, A100 (40GB/80GB).
*   **Config Tips**:
    *   `data.batch_size`: Crank it up (128, 256, or more).
    *   `data.num_workers`: Increase to 8-16 to feed the GPU fast enough.
    *   `data.persistent_workers`: Set to `true` to keep workers alive.
    *   `data.prefetch_factor`: Set to 4 to buffer data.
    *   `training.amp`: **Essential** for A100s to utilize Tensor Cores.

```yaml
# Example Server Config
data:
  batch_size: 256
  num_workers: 16
  persistent_workers: true
  prefetch_factor: 4

training:
  amp: true
```
## 8. Troubleshooting & Lessons Learned

### Critical Bug: Padding Mask in Transformers
**Symptom**: Model converges to a "Lazy Local Minimum" (predicts only the first word, e.g., "So .") and Validation Loss plateaus around 5.0.
**Cause**:
1.  **Variable Lengths**: ASL videos vary in length (e.g., 50 to 500 frames).
2.  **Padding**: To batch them, shorter videos are padded with Zeros to match the longest video.
3.  **Self-Attention**: Without a mask, the Transformer attends to *everything*, including the zeros.
4.  **Noise**: Since ~50% of a batch is padding, the model sees 50% "darkness/noise" and fails to learn patterns.
**Fix**:
-   Pass `key_padding_mask` to `nn.MultiheadAttention`.
-   This tells the model: "Ignore indices X, Y, Z".
-   **Result**: Loss drops to < 1.0, and model learns complex sentences.

### Common Issues
-   **NaN Loss**: Usually caused by Exploding Gradients (High LR) or Infinite Loss (Bad Data).
    -   *Fix*: Enable `zero_infinity=True` in CTCLoss and lower LR.
-   **OOM (Out of Memory)**: Caused by long sequences.
    -   *Fix*: Reduce `batch_size` and increase `accumulate_grad_batches`.
