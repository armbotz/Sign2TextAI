# Universal ML Sweep Architecture

This document provides a high-level overview of the `universal-ml` system. It is designed to help developers and AI agents understand the codebase structure, design patterns, and extension points to ensure modularity and prevent code duplication.

## 1. System Overview

The system is designed as a **framework-agnostic training engine** that decouples the *training loop* from the *model implementation* and *data loading*.

### Core Philosophy
*   **The Engine is Generic**: `src/core/engine.py` handles the training loop, logging, checkpointing, and reporting. It should **rarely** need modification for specific models.
*   **Adapters Handle Specifics**: `src/models/base.py` defines the interface. `src/models/pytorch.py` implements it for PyTorch. New frameworks (e.g., JAX, TensorFlow) would need their own adapters.
*   **Config Driven**: Everything is controlled via YAML configuration files using `omegaconf`.

### Data Flow
```mermaid
graph TD
    Config[YAML Config] --> Runner[run_sweep.py]
    Runner --> Engine[Engine (src/core/engine.py)]
    
    subgraph "Core Loop"
        Engine --> Data[DataProvider (src/data/*)]
        Engine --> Model[ModelAdapter (src/models/*)]
        Engine --> State[TrainerState (src/core/state.py)]
    end
    
    Data --> Batch[Batch Dict]
    Batch --> Model
    Model --> Metrics[Loss/Metrics]
    Metrics --> Engine
```

## 2. Directory Structure

```text
tools/universal-ml/
├── config/                     # Configuration files
│   ├── asl_base.yaml           # Base settings (defaults)
│   ├── geometry_ctc_sweep.yaml # [NEW] Geometry Feature Benchmarks
│   ├── decoder_geometry_*.yaml # [NEW] Seq2Seq Geometry Sweeps
│   └── ...
├── reports/                    # Output directory (logs, checkpoints, tensorboard)
├── src/
│   ├── core/                   # The generic training machinery
│   │   ├── engine.py           # Main training loop (Train/Val/Save)
│   │   └── state.py            # Tracks global step, best metrics, epoch
│   ├── data/                   # Data loading logic
│   │   ├── base.py             # Abstract Base Class for DataProviders
│   │   ├── asl.py              # ASL-specific implementation (Parquet + Manifest)
│   │   └── tokenizer.json      # Shared tokenizer
│   ├── models/                 # Model logic
│   │   ├── base.py             # Abstract Base Class for ModelAdapters
│   │   ├── pytorch.py          # PyTorch generic adapter (handles device, amp, saving)
│   │   └── architectures/      # Actual neural network definitions (nn.Module)
│   ├── scripts/                # Utility scripts
│   │   ├── train_tokenizer.py  # BPE Tokenizer Trainer
│   │   └── inspect_glosses.py  # [NEW] Gloss Data Inspection
│   └── run_sweep.py            # Entry point
└── ARCHITECTURE.md             # This file
```

## 3. Key Components

### 3.1. The Engine (`src/core/engine.py`)
*   **Responsibility**: Iterates through epochs and batches, logs to TensorBoard, saves checkpoints, handles interrupts (`Ctrl+C`).
*   **Metric Logic**: Correctly averages validation metrics (WER/BLEU) by dividing by `metrics_steps` (actual computed batches) rather than total batches, ensuring accuracy even when using limited validation subsets.
*   **Input**: A `config` dict, a `DataProvider`, and a `ModelAdapter`.
*   **Invariant**: The Engine does not know *what* the model is (CNN, Transformer, etc.) or *what* the data is (Images, Text, Audio). It just passes batches to `model.train_step()`.

### 3.2. Model Adapter (`src/models/`)
*   **Interface**: Defined in `base.py`.
*   **Key Methods**:
    *   `train_step(batch) -> metrics`: Performs forward/backward pass, returns loss dict.
    *   `val_step(batch) -> metrics`: Performs inference, returns validation metrics.
    *   `save(path)/load(path)`: Handles serialization.
*   **PyTorchAdapter (`pytorch.py`)**:
    *   Handles `device` movement (GPU/CPU).
    *   Handles `AMP` (Automatic Mixed Precision).
    *   Handles `GradScaler` and `Optimizer` stepping.
    *   **Extension**: If you add a new Model Architecture (e.g., `MyNewModel`), you usually **do not** need to change `PyTorchAdapter`. You just instantiate `MyNewModel` inside `_init_model`.
    *   **Available Architectures**:
        *   `tcn`: Temporal Convolutional Network.
        *   `transformer`: Encoder-only Transformer.
        *   `lstm` / `gru`: RNN baselines.
        *   `gcn`: Spatial-Temporal Graph Convolutional Network (Uses `gcn.STGCN`). Requires 7-channel input.
        *   `clip`: SignCLIP (Contrastive Language-Image Pretraining). Uses Conformer (Video) + DistilBERT (Text).
        *   `seq2seq`: Encoder-Decoder Translation. Uses Conformer (Encoder) + Transformer (Decoder).
            *   **Hybrid CTC/Attention**: The Encoder is trained with a CTC Auxiliary Loss to force alignment, while the Decoder learns to generate clean text via Cross-Entropy.
            *   **Unified Scheduling**: Supports dynamic scheduling of `ctc_weight`, `token_masking_prob`, and `teacher_forcing_ratio`.

### 3.4. Unified Scheduler (`src/utils/scheduler.py`)
*   **Purpose**: Manages time-dependent hyperparameters (LR, Masking Prob, CTC Weight) centrally.
*   **Config**: Defined under `training.scheduling` block. Supports `linear`, `step`, and `cosine` decay modes.
*   **Usage**: `PyTorchAdapter` queries `scheduler.get_value(name, epoch)` at the start of each training step.

### 3.5. Data Provider (`src/data/`)
*   **Interface**: Defined in `base.py`.
*   **Key Methods**:
    *   `get_train_loader() -> DataLoader`
    *   `get_val_loader() -> DataLoader`
*   **ASLDataProvider (`asl.py`)**:
    *   Reads Parquet files.
    *   **Dynamic Interface**: Reads `dataset_manifest.json` to auto-configure `input_dim`, `num_landmarks`, and feature structures.
    *   **Feature Selection (NEW)**: Supports `use_features=['landmarks', 'geometry']`.
        *   Uses robust `feature_indices` based on manifest structure, replacing fragile legacy channel slicing.
        *   Guarantees correct feature alignment (no scrambling of X/Y coords).
    *   **Legacy Channel Slicing**: Still supported for backward compatibility (e.g., `used_channels=[0,1,6]`).
    *   **Tokenization**: Handles both Word-level and BPE tokenizers.
    *   **Augmentation**:
        *   **Gaussian Noise**: Jitter coordinates to prevent memorization (`aug_noise_sigma`).
        *   **Time Scaling**: Stretching/Squeezing sequence length (`aug_time_scale`).

## 4. Configuration System

The system uses a hierarchical configuration:

1.  **Base Config** (e.g., `asl_base.yaml`): Sets defaults for `trainer`, `data`, `model`.
2.  **Experiment Config** (in `architecture_sweep.yaml`): Defines a specific experiment (e.g., "tcn_baseline").
3.  **Overrides**: The experiment config can override specific keys (e.g., `model.dropout=0.3`).

**Merging Logic** (`run_sweep.py`):
`Final Config = OmegaConf.merge(Base Config, Experiment Overrides)`
*   Uses `OmegaConf` to robustly handle deep keys (e.g., `training.scheduling.ctc_weight.start=0.5`) and type conversion.
*   **Global Overrides**: Can apply settings to ALL experiments in a sweep (e.g., changing batch size for every run).

## 5. Extension Guide

### How to Add a New Model Architecture
1.  Create the PyTorch model file in `src/models/architectures/my_model.py`.
2.  Update `src/models/pytorch.py`:
    *   Import your model.
    *   Update `_init_model` to instantiate it based on `config['model']['type']`.
3.  Add a new entry in `architecture_sweep.yaml` with `model.type: my_model`.

### How to Add a New Dataset
1.  Create `src/data/my_dataset.py` implementing `BaseDataProvider`.
2.  Update `run_sweep.py`'s `get_data_provider` function to return your new provider when `config['data']['type'] == 'my_dataset'`.
3.  Create a config file (e.g., `my_dataset_base.yaml`).

### How to Add a New Metric
1.  Update `src/models/pytorch.py` (or relevant adapter).
2.  Calculate the metric in `val_step`.
3.  Add it to the returned `metrics` dictionary.
4.  (Optional) Update `Engine._validate_epoch` if you need special logging casing (e.g., `val_wer` -> `Val_WER`).

## 6. Best Practices for Refactoring

*   **Don't Duplicate Logic**: If you need to change how checkpoints are saved, change it in `ModelAdapter.save`, not in `Engine`.
*   **Keep Engine Clean**: The `Engine` should remain focused on the loop. Do not add data-specific preprocessing or model-specific loss calculations there.
*   **Use Configs**: Avoid hardcoding constants. Put them in `yaml` and read them via `self.config`.

## 7. Configuration Reference

This section documents all available configuration keys found in the codebase.

### 7.1. Trainer (`trainer`)
Controls the training loop execution.

| Key | Default | Description |
| :--- | :--- | :--- |
| `epochs` | `20` | Total number of epochs to train. |
| `lr` | `0.001` | **Legacy**: Often overridden by `training.lr`. Initial learning rate. |
| `log_dir` | `reports/runs` | Directory where logs and checkpoints are saved. |
| `debug` | `False` | If `True`, runs only 1 epoch and minimal batches for testing. |
| `overfit_batch` | `False` | If `True`, trains on a single batch repeatedly to verify model capacity. |
| `resume_checkpoint_type` | `last` | Which checkpoint to load when resuming: `last`, `best`, or `interrupted`. |
| `limit_train_batches` | `None` | (Debug) Limit number of batches per epoch. |
| `accumulate_grad_batches` | `1` | Number of batches to accumulate gradients before stepping optimizer. |
| `early_stopping` | `True` | Stop training if validation loss doesn't improve for `patience` epochs. |
| `patience` | `10` | Number of epochs to wait before early stopping. |
| `limit_val_batches_metrics` | `None` | Limit expensive metric calc (WER) to first N batches. `None` = All. |

### 7.2. Data (`data`)
Controls data loading and preprocessing.

| Key | Default | Description |
| :--- | :--- | :--- |
| `type` | `asl` | The data provider to use (matches `get_data_provider` in `run_sweep.py`). |
| `root` | `data` | Path to the dataset root (folder or zip). |
| `batch_size` | `32` | Batch size per worker. |
| `num_workers` | `4` | Number of DataLoader workers. |
| `persistent_workers` | `False` | Keep workers alive between epochs (faster but uses more RAM). |
| `prefetch_factor` | `2` | Number of batches to prefetch per worker. |
| `masking_ratio` | `0.0` | Percentage of frames to mask (uses **Chunk Masking** of 10 frames). |
| `max_frames` | `None` | Filter out sequences longer than this (e.g., `500`). |
| `processed_folder` | `processed_data` | Folder name within `root` to look for parquet shards. |
| `used_channels` | `None` | List of channel indices to keep (e.g., `[0,1,6]`). If `None`, uses all. |
| `use_features` | `None` | **[NEW]** List of features to use from manifest (e.g., `['landmarks', 'geometry']`). |

### 7.3. Model (`model`)
**Strict Configuration Policy**: The system now enforces strict argument validation. All keys under `model:` in the YAML are passed directly to the model constructor.

#### 7.3.1. General Parameters
Shared by most architectures (GRU, LSTM, Transformer, Conformer).

| Key | Default | Description |
| :--- | :--- | :--- |
| `type` | `asl` | Architecture alias (`gru`, `lstm`, `transformer`, `conformer`, `gcn`, `tcn`). |
| `input_dim` | `602` | Input feature dimension. |
| `hidden_dim` | `256` | Internal hidden dimension (Width). |
| `num_layers` | `4` | Number of layers (Depth). |
| `dropout` | `0.1` | Dropout probability. |
| `num_classes` | `2000` | Output vocabulary size (must match Tokenizer). Now typically `8000`. |

#### 7.3.2. Conformer Specifics
| Key | Default | Description |
| :--- | :--- | :--- |
| `nhead` | `4` | Number of Attention Heads. |
| `kernel_size` | `15` | **[NEW]** Convolution kernel size (Odd number). Controls local context window. |
*    **Flash Attention**: Conformer uses `batch_first=True` to enable PyTorch SDPA Flash Attention.
*    **Permutations**: Input is transposed to `(Batch, Time, Dim)` natively.

#### 7.3.3. SignCLIP Specifics
| Key | Default | Description |
| :--- | :--- | :--- |
| `architecture` | `clip` | Must be set to `clip` to use the CLIP wrapper. |
| `model.type` | `conformer` | The video encoder to use inside CLIP. |

#### 7.3.4. GCN Specifics
| Key | Default | Description |
| :--- | :--- | :--- |
| `hidden_dim` | `64` | **[NEW]** Base channels (Start width). Multiplied by layer growth. |
| `num_layers` | `9` | **[NEW]** Total depth. **MUST** be a multiple of 3 (e.g. 3, 6, 9) for proper Scaling logic. |

#### 7.3.5. Seq2Seq Specifics
| Key | Default | Description |
| :--- | :--- | :--- |
| `decoder_layers` | `2` | Number of Decoder Transformer layers. |
| `decoder_heads` | `4` | Number of Attention Heads in Decoder. |
| `target_vocab_size` | `2000` | Output vocabulary size (must match Tokenizer). |
| `pretrained_run_id` | `null` | (Optional) ID of a pre-trained encoder run to load weights from. |

#### 7.3.7. Multi-Encoder Specifics
**Dual-Encoder architectures** process Hands and Body separately before Fusion.
**Common Params**: `hidden_dim`, `num_layers` (Main Encoder), `acc_layers` (Stream Encoders).

1.  **`asl_translator` (GCN+Squeeze)**:
    *   **Streams**: Hands `(ShiftGCN)` + Body `(ShiftGCN)` -> Fusion -> Main `(SqueezeFormer)`.
    *   **Adjacency**: Uses specialized split adjacency matrices `A_hands`, `A_body` that skip bridge connections.
    *   **Optimization**: Uses Channel-First `(N, C, T, V)` layout with `Conv2d` for speed.

2.  **`dual_conformer` (Pure Attention)**:
    *   **Streams**: Hands `(Conformer)` + Body `(Conformer)` -> Fusion -> Main `(Conformer)`.
    *   **Layers**: Stream depth controlled by `acc_layers`. Main encoder depth by `num_layers`.
    *   **Fusion**: Concatenation + Linear Projection.

#### 7.3.6. Training (`training`)
Controls optimization and loss functions.

| Key | Default | Description |
| :--- | :--- | :--- |
| `mode` | `finetune` | `pretrain` (reconstruction loss) or `finetune` (CTC loss). |
| `amp` | `False` | Enable Automatic Mixed Precision (FP16). |
| `lr` | `0.001` | Learning rate for the optimizer. |
| `weight_decay` | `1e-4` | L2 regularization factor. |
| `scheduler` | `one_cycle` | LR Scheduler: `one_cycle` or `plateau`. |
| `zero_infinity` | `True` | If `True`, zero out infinite CTC losses (prevents NaNs). |
| `anti_blank_weight` | `0.0` | Penalty weight for predicting the Blank token (prevents "safe" blank predictions). |
| `ctc_weight` | `0.0` | **[Hybrid]** Weight of the CTC Auxiliary Loss (0.0 = Pure Attention, 1.0 = Pure CTC). |
| `token_masking_prob` | `0.0` | Probability of replacing input tokens with `[MASK]` token (for robust encoding). |
| `scheduled_sampling` | `False` | Enable scheduled sampling (Decoder feeds on its own predictions during training). |

### 7.4. Scheduling (`training.scheduling`)
Any float parameter in `training` or `model` can be scheduled over the course of training.
```yaml
scheduling:
  ctc_weight:
    start: 0.5
    end: 0.0
    start_epoch: 0
    end_epoch: 30
    mode: "linear" # linear, step, cosine
```

### 7.5. Component Fusion (Multi-K V2)
**New in V2**: The system now supports "Component-Based Tokenization", where different body parts are tokenized separately.

*   **Config**: Defined under `model.components` (e.g., `hands`, `face`, `pose`).
*   **Data Flow**:
    1.  `ASLDataset` loads tokens for each component (e.g., `hands_left`, `face`).
    2.  `PyTorchAdapter` initializes separate `nn.Embedding` layers for each component stream.
    3.  **Embeddings**: Each component can have multiple "K" streams (e.g., K=64, K=256).
    4.  **Fusion**: All embeddings are concatenated and projected to `model.input_dim` via a linear layer.
*   **Key Params**:
    *   `model.input_type='tokens'`: Activates this mode.
    *   `model.token_embed_dim`: Dimension of *individual* stream embeddings (e.g., 64).
    *   `model.input_dim`: Target dimension *after* fusion (e.g., 256 for Conformer).

## 8. Utility Scripts

### 8.1. Tokenization V2 (`src/scripts/run_tokenization_v2.py`)
**Purpose**: Generates component-specific semantic tokens from raw landmarks.
*   **Input**: Parquet files with global landmarks.
*   **Process**:
    1.  **Extract**: Slices landmarks into semantic groups (Hands, Face, Pose).
    2.  **Normalize**: Applies logical normalization (e.g., root-centering hands).
    3.  **Cluster**: Runs MiniBatch K-Means on each group/stream.
    4.  **Tokenize**: Assigns cluster IDs to every frame.
*   **Output**: New Parquet files containing `token_ids_{component}_{k}` columns.

```
