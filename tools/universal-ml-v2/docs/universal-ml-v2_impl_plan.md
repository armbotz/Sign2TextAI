# Universal ML v2 Master Implementation Plan

## 1. Overview
This is the **Final Master Blueprint for Universal-ML V2**.

It incorporates your original constraints (ASL focus, high RAM, limited VRAM) with the critical improvements identified in the critique (Branching topologies, Schema Mapping, Artifact Management, and Dry-Run Initialization).

This architecture is designed to be a "Lego-kit" for sequence modeling, capable of handling ASL today and Wildfire/Stocks tomorrow.

---

### 1. Directory Structure: The "Artifact Store" Pattern

We treat every experiment run not just as a log folder, but as a self-contained product that includes everything needed to run inference on a new machine.

```text
universal-ml-v2/
├── README.md                   # Project Documentation & Setup Guide
├── pyproject.toml              # Dependencies & Package Definition
├── .gitignore                  # Git Exclusions
├── docs/                       # SYSTEM DOCUMENTATION
│   ├── implementation_plan.md  # This Master Blueprint
│   ├── architecture.md         # High-level overview, The Registry, Builder, DAG logic
│   ├── adding_modules.md       # "How to add a new Layer/Block/Model"
│   ├── api_reference.md        # High-level class overview
│   └── deployments/            # ONNX export, Inference usage
├── config/                     # Configuration Templates
│   ├── defaults/               # (e.g., stgcn_asl.yaml, transformer_stocks.yaml)
│   └── sweeps/                 # Sweep definitions
├── scripts/                    # Entry Points
│   ├── train.py                # Single run entry point
│   └── sweep.py                # Orchestrator for multiple runs
├── src/
│   ├── core/
│   │   ├── registry.py         # The Component Store (@register)
│   │   ├── config_parser.py    # OmegaConf (Merging/CLI/Interpolation) + Pydantic (Validation)
│   │   ├── io_manager.py       # Handles the "Artifact Store" hierarchy
│   │   ├── distributed.py      # Accelerated Multi-GPU/AMP primitives
│   │   └── system.py           # Windows Priority & GC Utils
│   ├── data/
│   │   ├── io.py               # Parquet Shard Loader & Integrity Validator
│   │   ├── preprocessing.py    # Stateful processors (Scaler, Tokenizer) - FIT/TRANSFORM/SAVE
│   │   ├── augmentation/       # Domain-specific augmentation modules
│   │   │   ├── geometric.py    # Rotate, Scale, Mirror (Numpy)
│   │   │   ├── signal.py       # Noise, Masking, Jitter (Numpy)
│   │   │   └── text.py         # Token Masking, Word Dropout
│   │   └── loader.py           # Generic Dataset, BucketSampler, & PadCollate
│   ├── modeling/
│   │   ├── builder.py          # The "Dry Run" Constructor
│   │   ├── meta_arch.py        # SequentialMetaModel & GraphMetaModel
│   │   ├── layers/
│   │   │   ├── atomic.py       # Wrappers (Linear, Conv1d, Dropout)
│   │   │   ├── functional.py   # Permute, Reshape, View
│   │   │   ├── combiners.py    # Fusion logic (Concat, Sum, Attention)
│   │   │   ├── common/         # Shared Sub-components (The "Lego" pieces)
│   │   │   │   ├── graph.py    # Adjacency, GCNConv (Spatial only)
│   │   │   │   ├── attention.py # MultiHeadAttn, RelPosEnc
│   │   │   │   └── embeddings.py # PositionalEncoding, InputEmbeddings
│   │   │   └── blocks/         # High-level Composite Blocks
│   │   │       ├── stgcn.py    # STGCNBlock (uses common/graph.py)
│   │   │       ├── conformer.py # ConformerBlock
│   │   │       └── transformer.py
│   │   └── models/             # Full Model Definitions (if not using MetaArch)
│   │       └── clustering/     # Non-DL Models (KMeans, GMM)
│   │           ├── kmeans.py
│   │           └── gmm.py
│   ├── engine/
│   │   ├── runners/            # Execution Logic
│   │   │   ├── base.py         # AbstractRunner
│   │   │   ├── deep_learning.py # Standard Trainer + Model EMA
│   │   │   └── clustering.py   # Offline Clustering
│   │   ├── task_adapter.py     # Schema Mapper (Data Dict -> Model Args)
│   │   ├── checkpointer.py     # Atomic saving/loading logic
│   │   ├── logger.py           # Tensorboard/WandB abstraction
│   │   ├── scheduler.py        # Generic Parameter Scheduling (LR, Dropout, CTC)
│   │   └── callbacks.py        # Interrupt handling, Batch Size Auto-Tuning
│   ├── evaluation/
│   │   ├── dispatcher.py       # Manages list of active metrics
│   │   └── metrics.py          # BLEU, WER, RMSE, Accuracy
|   ├── inference/
|   |   ├── predictor.py        # Standalone inference class
|   |   └── export.py           # ONNX/TorchScript conversion
|   └── visualization/          # Debugging Tools
|       ├── plotter.py          # Matplotlib/OpenCV skeleton rendering
|       └── gif_maker.py        # Batch -> GIF for Tensorboard
├── tests/                      # Mirror of src/ structure (Pytest)
│   ├── core/
│   ├── data/
│   ├── modeling/
│   ├── engine/
│   ├── evaluation/
│   ├── inference/
│   └── visualization/
├── data/                       # GLOBAL DATA STORE (Configurable Path, in reality, probably not inside universal-ml-v2)
│   ├── dataset_index.json      # Fast-loading cache
│   └── artifacts/              # SHARED PREPROCESSING STATE (Generated once)
│   |   ├── preprocessor_state.json
│   |   └── tokenizer.json
|   └── (possible data shards here, eg train_*.parquet + val_*.parquet)
└── experiments/                # THE ARTIFACT STORE (Configurable Global Path)
    └── {Experiment_Name}/
        └── {Run_ID}/
            ├── config_resolved.yaml
            ├── artifacts/      # CRITICAL: Replicability
            │   ├── git_commit.txt          # Code version tracking
            │   └── schema_map.json         # Experiment-specific mapping
            ├── checkpoints/
            │   ├── last.ckpt
            │   └── best_bleu.ckpt
            └── logs/           # Tensorboard & CSV

```

---

### 2. Module 1: The Configuration & Schema Mapper

**Problem Solved:** Decoupling the Model from the Dataset names (e.g., "keypoints" vs "stock_price").

We use a **Task Adapter** configured via YAML.

**Config Example (`stgcn_asl.yaml`):**

```yaml
task:
  type: "sequence_translation" # Defines loss logic (CrossEntropy + CTC)
  
  # SCHEMA MAPPING: Connects Dataset keys to Model inputs
  input_mapping:
    x: "keypoints"        # Batch['keypoints'] -> Model.forward(x=...)
    lengths: "lengths"    # Batch['lengths']   -> Model.forward(lengths=...)
  
  target_mapping:
    targets: "token_ids"  # Batch['token_ids'] -> Loss(targets=...)

  # LOSS CONTROL: Label Smoothing (Default: 0.0)
  loss_params:
    label_smoothing: 0.0  # 0.0 = Off. Recommended: 0.1 for regularization.

  # TEXT AUGMENTATION: Prevent Posterior Collapse (Blind Decoder)
  text_augmentation:
    token_mask_prob: 0.15 # Replace input tokens with [UNK]
    word_dropout: 0.0     # Drop words entirely

  # INFERENCE LOGIC: Decodes raw logits to human-readable output
  decoding:
    strategy: "ctc_greedy" # or "beam_search"
    vocab_path: "artifacts/tokenizer.json"

data:
  root_dir: "data/"       # Global path support
  force_reindex: false    # If true, ignores dataset_index.json and rescans
  num_workers: 4          # Limit to 4-6 based on CPU constraint
  prefetch_factor: 2
  pin_memory: true

training:
  seed: 42                       # Global seed for Random, Numpy, PyTorch
  max_epochs: 100
  effective_batch_size: 128      # Mathematical batch size (accumulates gradients until this is reached)
  max_physical_batch: 32         # Hard limit on samples per forward pass (CPU/RAM constraint)
  auto_tune_batch_size: true     # If true, runs calibration to find max_vram_tokens (Dynamic Memory Limit)
  gradient_clip_val: 1.0         # Clip gradients to this norm (Prevents exploding gradients)
  mixed_precision: "fp16"        # or "bf16" for 40-series GPUs
  debug: false                   # If true, runs 1 train batch and 1 val batch then exits (Sanity Check)
  early_stopping:
    monitor: "val_loss"
    patience: 10
    mode: "min"

preprocessing:
  scaler:
    type: "standard_scaler"
    method: "fit_on_train" # or load_from_path
  tokenizer:
    type: "bpe"
    vocab_size: 8000

```

**Implementation Strategy:**

*   **OmegaConf Integration:** We use `OmegaConf` to handle hierarchical configurations.
    *   *Order:* `Default Config` -> `Experiment Config` -> `CLI Overrides`.
    *   *Interpolation:* Supports `${data.root_dir}/processed` syntax to avoid path duplication.
    *   *Benefit:* Allows easy switching of global paths (e.g., `python train.py data.path="D:/NewData"`) without editing files.
*   **`TaskAdapter` Class:** Acts as the bridge in the training loop.
    *   **Input Handling:** Grabs keys defined in `input_mapping` from the batch and creates `**kwargs` for the model.
    *   **Loss Encapsulation:** Exposes a `compute_loss(model_output, batch)` method. This moves specific loss logic (e.g., "Combine CrossEntropy + CTC with weights") out of the generic Runner and into the Task definition.
    *   **Decoding Interface:** Exposes a `decode(model_output)` method. This allows the Runner to convert logits to strings (using the configured strategy/tokenizer) *before* passing them to the Metric Dispatcher. This keeps Metrics generic (they just compare String A vs String B).
*   **Resume with Override:**
    *   When resuming a run (same Run ID), the system loads `config_resolved.yaml`.
    *   It accepts a "Delta Config" (e.g., from CLI or Sweep).
    *   **Validation:** Only "Mutable" parameters (Learning Rate, Batch Size, Max Epochs) can be overridden. "Immutable" parameters (Model Architecture, Input Dimensions, Tokenizer) trigger an error if changed, ensuring structural integrity while allowing dynamic training adjustments.

---

### 3. Module 2: The Modular Modeling Engine

**Problem Solved:** Supporting "Dual Encoders", "Auto-Dimensioning", and "Hybrid Architectures" (e.g., Custom Graph Networks) without monolithic files.

#### A. The Hierarchy
We split the modeling logic into three distinct levels to maximize reusability:

1.  **`layers/common/`**: The shared logic.
    *   *Example:* `GraphConv` (Spatial logic only), `PositionalEncoding`.
    *   *Use Case:* You want to build a custom GNN that doesn't look like ST-GCN. You import `GraphConv` directly.
2.  **`layers/blocks/`**: The standard architectural units.
    *   *Example:* `STGCNBlock` (Combines `GraphConv` + `Conv2d` + `Residual`).
    *   *Use Case:* You want to use a standard, proven block in your sequence.
3.  **`layers/combiners.py`**: Fusion logic for branching topologies.
    *   *Example:* `ParallelConcat`, `GatedSum`, `AttentionFusion`.
    *   *Use Case:* Merging "Hand" and "Body" branches using a learned attention weight instead of simple concatenation.
4.  **`models/clustering/`**: Non-Deep Learning models.
    *   *Example:* `KMeans`, `GMM`.
    *   *Use Case:* You configure `type: kmeans` in YAML. The builder returns this object. The `ClusteringRunner` uses its `fit()` method instead of `forward()`.

#### B. The Meta-Architecture (`GraphMetaModel`)

This replaces `nn.Sequential`. It supports a list of layers, but layers can be containers.

**Strict Contract:** All models (and MetaModels) must return a `dict[str, Tensor]`.
*   Standard key: `out` (Main prediction).
*   Auxiliary keys: `aux_ctc`, `encoder_out` (for hybrid losses).

**YAML Topology Definition (DAG Support):**

We support explicit `name` and `inputs` tags. If `inputs` is omitted, it defaults to the previous layer's output.

```yaml
model:
  type: graph
  layers:
    # 1. Input Stem
    - { name: "stem", type: "stgcn_embedding", hidden_dim: 64 }
    
    # 2. Branch A (Processing)
    - { name: "branch_a", inputs: ["stem"], type: "conformer_stack", layers: 2 }
    
    # 3. Branch B (Skip Connection / Parallel)
    - { name: "branch_b", inputs: ["stem"], type: "conv1d_subsample", stride: 1 }
    
    # 4. Fusion (A + B)
    - { name: "fusion", inputs: ["branch_a", "branch_b"], type: "concat_fusion" }
    
    # 5. Decoder
    - { name: "out", inputs: ["fusion"], type: "transformer_decoder" }
```

#### B. The "Dry Run" Initialization

We solve the `input_dim: auto` problem by physically running a dummy tensor through the layers during construction.

**`src/modeling/builder.py` Logic:**

1. **Context:** Enforce `torch.no_grad()` and `device='cpu'` to prevent VRAM fragmentation.
2. **Auto-Discovery:** Before lookup, the builder recursively imports all Python modules in `src/modeling/` to ensure all `@register` decorators are executed.
3. **Registry Lookup:** Uses `src.core.registry` to resolve the string `type` (e.g., "stgcn_embedding") into a class constructor.
4. **Check Type:** If the requested component is **not** a `nn.Module` (e.g., `KMeans`), instantiate and return immediately (Skip Dry Run).
3. **Deep Learning Initialization:**
    *   Create a Dummy Tensor `(1, Input_Channels, 2)`. # Minimal seq_len to resolve dims
    *   Iterate through the config list.
    *   **Instantiate Layer**: If `input_dim` is "auto", inspect `current_dummy_tensor.shape[1]`.
    *   **Forward Pass**: `current_dummy_tensor = layer_i(current_dummy_tensor)`.
    *   **Store Layer**: Add to module list.
    *   **Repeat**.

---

### 4. Module 3: The Stateful Preprocessing Pipeline

**Problem Solved:** Ensuring inference uses the *exact* same scaling/tokenization as training.

Everything that transforms data *before* the GPU must be a class with `fit()`, `transform()`, and `save()`.

* **`src/data/preprocessing.py`**:
* **`PreprocessorManager`**: Holds a list of processors.
    *   **Tokenizer**: Wraps the **HuggingFace `tokenizers`** library (Rust backend) instead of pure Python. This is critical for training BPE on large corpora without stalling the CPU.
* **Lifecycle**:
    * **Global Check:** Checks `config.data.root_dir/artifacts/` for `preprocessor_state.json` and `tokenizer.json`.
    * **Found:** Loads them immediately. This ensures all experiments using this dataset share the exact same normalization and vocabulary, preventing data leakage or drift between runs.
    * **Missing:** Instantiates from YAML and runs the fitting strategies.
        *   **Scaler Strategy (Incremental):** Uses `partial_fit`. The system iterates through **every Parquet shard** in the training set sequentially. It loads one shard, updates the scaler's running statistics (Mean/Std) using the whole shard, and then unloads it. This guarantees the scaler is fitted on the **entire training dataset** while strictly adhering to the RAM limit.
        *   **Tokenizer Strategy (Global Load):** Unlike the scaler, text data is lightweight. The system uses **PyArrow** to read *only* the target text column (e.g., "sentence") from **all training shards** into a single in-memory list. This allows the BPE trainer to see the global vocabulary context immediately without disk thrashing or complex streaming logic.
    * **Save:** Serializes artifacts to `config.data.root_dir/artifacts/` immediately after fitting.
* **Transform:** Applies `transform()` to every batch (Data Loader calls this).

---

### 5. Module 4: Data Loading (Parquet)

**Problem Solved:** Efficiently reading sharded datasets without intermediate conversion steps.

* **`src/data/io.py`**:
        *   **`ParquetDataset`**: A PyTorch Dataset class.
        *   **Integrity Check & Metadata Cache**: 
            *   Includes a `validate_shards(paths)` method.
            *   **Optimization**: On the first run, it scans all Parquet footers to extract sequence lengths and validity. It saves this to `dataset_index.json` in the data folder.
            *   **Subsequent Runs**: Checks `config.data.force_reindex`. If false, loads `dataset_index.json` instantly, bypassing thousands of file reads. This reduces startup time from minutes to seconds.
        *   **Initialization**: Accepts a directory path and a split pattern (e.g., `"train_*"`). Uses `glob` to find matching shards and **explicitly sorts them** to ensure deterministic ordering across OSs.
        *   **Row Group Optimization**: To mitigate Parquet's slow random-row access, we enforce **Row Group Alignment**. The dataset metadata ensures that `__getitem__` reads are aligned with Parquet Row Groups where possible, or utilizes `pyarrow`'s internal chunk cache to minimize decompression overhead.
        *   **Hybrid Auto-Bucket Sampler (`HybridBucketSampler`)**:
            *   **Logic**: Accepts `max_vram_tokens` (dynamic) and `max_physical_batch` (static).
            *   **Binning**: Groups sequences by length.
            *   **Shuffling**: Ensures global shuffling of batches to prevent length bias, while maintaining efficient packing within each batch.
            *   **Batch Construction**: Adds samples to a batch until *either* `max_physical_batch` count is reached OR total tokens exceed `max_vram_tokens`.
            *   **Dynamic Injection**: `max_vram_tokens` is not hardcoded; it is injected by the Runner after calibration.
        *   **PadCollate**: A custom `collate_fn` in `loader.py` that accepts a batch of variable-length NumPy arrays (inside a dictionary). It pads them to the longest sequence *in that specific batch*, returning a **Dictionary of Tensors**. It injects a `lengths` key into the dictionary, ensuring seamless compatibility with the `TaskAdapter`'s `input_mapping`.
        *   **Caching Strategy**: To respect the **32GB Effective RAM** limit, we default to `cache_strategy="mmap"` (PyArrow Memory Mapping). This enables zero-copy access to large datasets located at **Global Paths** without saturating RAM. `cache_strategy="ram"` remains an option for smaller datasets.
    *   **Access**: `__getitem__` retrieves the row from the memory-mapped table (or disk), converts to NumPy, and passes it to the pipeline.
    *   **CPU Optimization**: Given the 4-6 core constraint, the DataLoader is configured with `persistent_workers=True` and `prefetch_factor=2`.
    *   **Memory Transfer**: `pin_memory=True` is enforced to enable DMA (Direct Memory Access) transfers from RAM to VRAM, bypassing the CPU.

* **`src/data/augmentation/`**:
    *   **Policy**: All augmentations default to `0.0` or `None` (Disabled) in code. They are only active if explicitly defined in the YAML config.
    *   **Optimization**: Complex loops (e.g., time warping) use **Numba** (`@jit`) to compile to machine code. Simple ops use vectorized NumPy.
    * **`geometric.py`**:
        * `RandomRotate(x)`: Matrix math on CPU (NumPy).
        * `RandomScale(x)`: Broadcast multiplication.
    * **`signal.py`**:
        * `TimeMask(x)`: Sets slices to 0.

* **The Pipeline:**
`Disk (Parquet)` -> `RAM (DataFrame)` -> `Augment (NumPy)` -> `Tokenizer (Ints)` -> `Text Augment (Masking)` -> `PadCollate` -> `Tensor` -> `GPU`.

---

### 6. Module 5: Metrics & Evaluation

**Problem Solved:** Hardcoded "BLEU" logic preventing generic use.

* **`MetricDispatcher`**:
* Config: `metrics: [{name: bleu, stage: val}, {name: rmse, stage: val}]`
* Logic: At the end of an epoch/step, iterates through active metrics.
* Accumulation: Handles the difference between "Average Loss" (step-wise mean) and "BLEU" (corpus-level calculation).

---

### 7. Module 6: The Modular Engine & Orchestration

**Problem Solved:** Monolithic training loops are hard to debug. We need an interactive "Sweep" system and support for different training paradigms (Deep Learning vs. Clustering).

#### A. The Orchestrator (`scripts/sweep.py`)
*   **Responsibilities**:
    1.  **Config Compilation**: Generates a list of `RunConfig` objects from the sweep YAML.
    2.  **Interactive Interrupts**: Catches `KeyboardInterrupt`.
        *   **Prompt**: `[C]ontinue (ignore), [N]ext Config, [E]nd Sweep?`
    3.  **Error Handling**: If a config is invalid for the selected model type, it logs a warning and skips to the next config automatically.

#### B. The Runners (`src/engine/runners/`)
We define an abstract base class `AbstractRunner` to support future expansion.

*   **`ClusteringRunner`**: Specialized for offline tasks (e.g., generating "Discretized Datasets" from keypoints).
    *   **Scalability**: Defaults to `MiniBatchKMeans` (Scikit-Learn) to support incremental fitting on datasets larger than RAM.
    *   **Output**: Runs `predict` to assign cluster IDs and saves the new dataset to the Global Output path.
*   **`DeepLearningRunner` (formerly `trainer.py`)**:
    *   **Responsibilities**: The standard PyTorch training loop with advanced resource management.
    *   **Startup: VRAM Auto-Calibration**:
        *   **Method**: `calibrate_batch_size()`.
        *   **Logic**: Loads model to GPU. Uses `torch.cuda.mem_get_info()` to find available VRAM. Reserves a safety buffer (e.g., 1.5GB).
        *   **Probe**: Runs binary search with dummy forward/backward passes to find the maximum safe token count (`max_vram_tokens`).
        *   **Log**: "Auto-Tuned Batch Limit: {N} tokens based on {X}GB Free VRAM."
    *   **Runtime: Dynamic OOM Recovery**:
        *   **Logic**: Wraps training steps in `try...except torch.cuda.OutOfMemoryError`.
        *   **Recovery**: On OOM, clears cache, slashes `max_vram_tokens` by 30%, and rebuilds the `train_dataloader` with the new limit. Resumes training immediately.
    *   **Optimization: Sample-Based Accumulation**:
        *   **Decoupling**: Separates "Physical Steps" (GPU forward passes) from "Mathematical Steps" (Optimizer updates).
        *   **Logic**: Accumulates gradients over multiple physical batches until `sum(samples) >= config.training.effective_batch_size`.
        *   **Scaling**: Scales loss dynamically: `loss = loss * (physical_batch_size / effective_batch_size)`.
    *   **Model EMA (Exponential Moving Average)**:
        *   Maintains a shadow copy of model weights with decay (e.g., 0.9999).
        *   *Benefit:* Smoothes out noise in the optimization trajectory. EMA weights often generalize significantly better than the final checkpoint for sequence tasks.
        *   *Usage:* Updated after every optimizer step. Saved alongside the main checkpoint.
    *   **Training Strategy (Curriculum)**:
        *   **Mixed Precision (AMP)**: Defaults to `bf16` (BFloat16) on RTX 40-series for better numerical stability (no GradScaler needed usually), falling back to `fp16` with `GradScaler` for older hardware.
        *   **Gradient Clipping**: Applies `torch.nn.utils.clip_grad_norm_` before stepping. Critical for preventing exploding gradients in Transformers and RNNs.
        *   **Stateful Parameter Updates**: Instead of polluting `forward()` with `epoch` arguments, we use a **Callback** at the start of each epoch to update model attributes directly (e.g., `model.decoder.teacher_forcing_ratio = new_value`). This keeps the model signature standard and export-friendly.
        *   **Freezing**: Checks config to freeze specific modules (e.g., `freeze_encoder_epochs: 5`) at the start of training.
        *   **Fast Dev Run**: If `debug: true`, the runner executes exactly **1 training batch** and **1 validation batch** then exits. This verifies the entire pipeline (Data -> Model -> Loss -> Metric -> Log) in seconds.
            *   **Performance Optimizations**:
        *   **Bottleneck Doctor**: The `Logger` tracks `batch_load_time` vs `gpu_compute_time`. If loading takes > 15% of total step time, it logs a warning: *"CPU Bottleneck Detected: Increase num_workers or check disk I/O"*.
        *   **Profiler**: Integrated `torch.profiler` context manager.
        *   **Metric Throttling**: Supports `limit_val_batches` and `val_check_interval`.
        *   **Fast Validation Decoding**: Forces `decoding.strategy="ctc_greedy"` during validation to avoid the computational overhead of Beam Search, reserving the expensive strategy for the `Inference` or `Test` phase.
        *   **System**: Calls `system.set_high_priority()` (Windows) on startup.
        *   **Precision**: Sets `torch.set_float32_matmul_precision('medium')`.
        *   **Compilation**: Wraps model with `torch.compile(model, backend=config.training.compile_backend)`.
            *   *Windows Note:* Defaults `compile_backend` to "auto". On Windows, "auto" attempts to import `triton`; if missing, it falls back to "eager" (no-op) or "cudagraphs" to prevent crashes, logging a warning.
        *   **Tuning**: Sets `torch.backends.cudnn.benchmark = True`.
        *   **Optimizer**: Uses `fused=True` (e.g., `AdamW(..., fused=True)`) to update weights in a single kernel launch.
            *   **Components**:
            *   **`Checkpointer`**: Saves `state_dict` and `config_resolved.yaml`. Implements "Atomic Saving" (write temp -> rename).
                *   *Windows Note:* Uses a robust rename utility that handles Windows file locking (retries or `shutil.move` fallback) to prevent `PermissionError` during antivirus scans or indexing.
            *   **`EarlyStopping`**: Monitors a metric (e.g., `val_loss`) and halts training if it fails to improve for `patience` epochs.
            *   **`Logger`**: Abstracts Tensorboard/WandB. Aggregates step-metrics vs epoch-metrics.
        *   **`Scheduler`**:
            *   **Generic Parameter Scheduling**: Not just for Learning Rate. Can target any float attribute in the **Model** OR the **TaskAdapter** (e.g., `ctc_weight`, `dropout_prob`, `token_mask_prob`). This allows dynamic weighting of loss components.
            *   **Chained Schedulers**: Supports `SequentialLR` to combine `Warmup` (Linear) + `Plateau` (ReduceLROnPlateau) or `Cosine`.
            *   **Config**:
                ```yaml
                scheduler:
                  lr: # Standard Optimizer LR
                    type: "sequential"
                    schedulers: [{type: "linear_warmup", steps: 1000}, {type: "cosine", T_max: 50000}]
                  ctc_weight: # Custom Model Parameter
                    type: "linear_decay"
                    start: 0.5
                    end: 0.0
                    epochs: 30
                ```

---

### 8. TDD Strategy & Test Requirements

**Philosophy: Test-Driven Development (TDD)**
We adopt a strict **"Test First"** workflow using **Pytest**. Before writing any functional code, we write a failing test that defines the expected behavior. This ensures the architecture is testable by design and prevents regression.

**Tooling:**
*   **Framework:** `pytest`
*   **Plugins:** `pytest-mock` (for mocking GPU/System calls), `pytest-cov` (for coverage).
*   **Config:** `pyproject.toml` (defines pythonpath).

**Workflow:**
1.  **Red:** Write a minimal unit test for the module (e.g., `test_registry.py`). Run it -> Fail.
2.  **Green:** Implement the module (e.g., `registry.py`) just enough to pass the test.
3.  **Refactor:** Optimize and clean up.

**Required Test Scopes:**
1.  **Unit Tests (The "Building Blocks"):**
    *   **Augmentation:** Create a synthetic constant array (e.g., all 1s). Apply `RandomScale(2.0)`. Assert output is all 2s.
    *   **Masking:** Apply `TimeMask`. Assert that the masked region is exactly 0.
    *   **Loss:** Feed a perfect prediction to the Loss function. Assert Loss == 0 (or near 0).
    *   **Config:** Load a sample YAML. Assert overrides (e.g., from CLI) are applied correctly.
2.  **Integration Tests (The "Wiring"):**
    *   **Builder Dry Run:** Define a config with `input_dim: auto`. Assert the builder constructs the model and runs a forward pass without crashing.
    *   **Overfit Batch:** Take 1 batch of data. Train for 100 epochs. Assert Loss approaches 0.
    *   **Artifact Roundtrip:** Save a `Preprocessor` or `Checkpoint`. Load it back in a fresh process. Assert state is identical.

---

### 9. Constraints & Limitations

**A. Hardware Specifications**
*   **RAM:** 64GB Total. **Usage Limit: ~32GB** (Leaving 32GB for OS/Background).
    *   *Optimization:* `PyArrow` memory mapping (`mmap`) is enforced for large datasets to prevent RAM saturation.
*   **CPU:** 12 Cores. **Allocation: 4 Cores (Preferable) - 6 Cores (Max)**.
    *   *Optimization:* `DataLoader` uses `persistent_workers=True` and `num_workers=4` (default) to respect the limit.
*   **GPU:** RTX 4070 (12GB VRAM).
    *   *Optimization:* Strict Mixed Precision (AMP), `torch.compile`, and Fused Optimizers are mandatory to maximize throughput on the 40-series architecture.

**B. Operational Priorities**
1.  **Primary Goal:** Universal ML Pipeline $\to$ MediaPipe Keypoints (Parquet) $\to$ English Translation Model.
2.  **System Stability:**
    *   **Windows Optimization:** Must use `HIGH_PRIORITY_CLASS` to prevent OS throttling during long training runs.
    *   **Garbage Collection:** Explicit `gc.collect()` calls required between sweeps to handle high RAM usage.
3.  **Global Path Management:**
    *   **Inputs:** Data Parquets are stored at arbitrary global paths (e.g., `D:/Datasets/`). The pipeline must accept these paths via config.
    *   **Outputs:** All generated artifacts (Checkpoints, Logs, Discretized Datasets from Clustering) must be savable to a global path (e.g., `E:/Output/`), keeping the code repository clean.

**C. Data Schema Constraints (ASL Prototype)**
The system must support the following Parquet schema for the initial ASL dataset integration tests.

*   **Parquet File Schema:**

| Column Name | Data Type | Description |
| :--- | :--- | :--- |
| `video_id` | String | Unique identifier for the video clip. |
| `sentence` | String | The target English translation. |
| `gloss` | String | The ASL gloss sequence (or empty string). |
| `keypoints` | List\<float\> | Flattened feature vector. Shape: `(T * 1147)`. |
| `mask` | List\<int\> | Validity mask (1=valid, 0=padding). Shape: `(T)`. |
| `length` | Int32 | Number of valid frames (`T`). |

*   **Feature Vector Structure (`keypoints`):**
    *   **Total Dimension per Frame:** 1147
    *   **Frame Rate:** 24 FPS
    *   **Composition:**
        1.  **Landmarks (Indices 0 - 859):**
            *   *Dimension:* 860
            *   *Structure:* 86 points $\times$ 10 channels (`x`, `y`, `z`, `vx`, `vy`, `vz`, `ax`, `ay`, `az`, `confidence`).
        2.  **Geometry (Indices 860 - 1146):**
            *   *Dimension:* 287
            *   *Components:*
                *   Static Bones (138 dim)
                *   Face Star Vectors (108 dim)
                *   Joint Angles (32 dim)
                *   Interaction Vectors (9 dim)

---

### 10. Implementation Roadmap (Incremental / Vertical Slice)

**Philosophy: The "Walking Skeleton"**
Instead of building all modules in isolation (Waterfall), we build a thin, end-to-end "slice" of the system first. We start with the **Real Data** and a **Simple Model** to establish a baseline, then expand the infrastructure, and finally plug in the complex architectures.

**Constraint:** All development and testing assumes **CUDA 11.8** availability.

#### Increment 0: Project Initialization & Documentation
*Goal: Establish the repository structure, dependency management, and system documentation.*

1.  **Environment Setup**:
    *   `pyproject.toml`: Define dependencies (PyTorch, OmegaConf, Pytest, etc.) and build system.
    *   `.gitignore`: Exclude `experiments/`, `data/`, `__pycache__`, and `.pytest_cache`.
2.  **Documentation**:
    *   `README.md`: Project overview, installation steps, and "Test First" philosophy.
    *   `docs/architecture.md`: High-level overview of the Registry, Builder, and DAG logic.
    *   `docs/adding_modules.md`: Guide on "How to add a new Layer/Block/Model".
    *   `docs/api_reference.md`: Placeholder for class overview.

#### Increment 1: The "Data-First" Baseline (Real Data + MLP)
*Goal: Load the specific ASL Parquet file, preprocess it (simple scaling), and overfit a simple MLP on the GPU.*

1.  **Core Foundation**:
    *   `src/core/registry.py`: Implement the `@register` decorator and lookup logic.
    *   `src/core/config_parser.py`: Implement basic OmegaConf loading and Pydantic validation.
2.  **Data Ingestion (Real Parquet)**:
    *   `src/data/io.py`: Implement `ParquetDataset`. Focus on reading the `keypoints` column from the ASL dataset.
    *   `src/data/loader.py`: Implement `PadCollate`. **Simplification:** Use standard `RandomSampler` and `num_workers=0` (Main Process) to avoid multiprocessing/deadlock issues during initial debugging.
    *   `src/data/preprocessing.py`: Implement a basic `StandardScaler` (fit on the current batch or a small subset for now) to ensure numerical stability.
3.  **Trivial Model**:
    *   `src/modeling/layers/atomic.py`: Implement `Linear` and `ReLU` wrappers.
    *   `src/modeling/meta_arch.py`: Implement `SequentialMetaModel` to chain them.
4.  **Basic Engine**:
    *   `src/engine/task_adapter.py`: Implement the mapping logic (`keypoints` -> `x`, `token_ids` -> `targets`) and `compute_loss` (CrossEntropy).
    *   `src/engine/runners/base.py` & `deep_learning.py`: Implement the basic training loop (Load -> Forward -> Loss -> Backward -> Step). **Simplification:** Disable Validation loop entirely to focus on training stability.
    *   `scripts/train.py`: The entry point.
5.  **Verification (Test)**:
    *   Run `python scripts/train.py` using the **actual ASL Parquet**.
    *   Assert that the Loss decreases and the model overfits on a small subset of the real data.
6.  **Documentation**:
    *   Update `README.md` with "Getting Started" steps for the baseline script.

#### Increment 2: The "Robust" Engine (Logging, Saving, Metrics)
*Goal: Turn the script into a reliable engine with observability and persistence.*

1.  **Observability**:
    *   `src/engine/logger.py`: Implement Tensorboard/WandB abstraction. Log loss per step.
    *   `src/core/io_manager.py`: Implement experiment folder creation (`experiments/{name}/{id}/`).
2.  **Persistence**:
    *   `src/engine/checkpointer.py`: Implement `save_checkpoint` and `load_checkpoint`.
    *   `src/core/system.py`: Implement Windows Priority setting and Garbage Collection utils.
3.  **Evaluation & Advanced Loading**:
    *   `src/engine/runners/deep_learning.py`: Enable the **Validation Loop**. Enable `num_workers > 0` (Multiprocessing) and verify stability.
    *   `src/data/loader.py`: Upgrade to `HybridBucketSampler` (Dynamic Batching).
    *   `src/evaluation/metrics.py`: Implement `BLEU` and `WER` classes.
    *   `src/evaluation/dispatcher.py`: Implement the logic to run metrics at the end of an epoch.
    *   `src/engine/callbacks.py`: Implement `EarlyStopping` and `ModelCheckpoint` (save best).
4.  **Verification (Test)**:
    *   Run training again. Interrupt with `Ctrl+C`.
    *   Resume training. Verify it loads the checkpoint.
    *   Check Tensorboard logs.
5.  **Documentation**:
    *   Update `docs/architecture.md` with details on the Checkpointing and Logging system.

#### Increment 3: Advanced Data & Preprocessing (The "Production" Pipeline)
*Goal: Handle the full complexity of the data (Augmentation, Global Artifacts, Tokenizer).*

1.  **Global Preprocessing State**:
    *   `src/data/preprocessing.py`: Upgrade to handle `preprocessor_state.json` and `tokenizer.json`. Implement the "Global Load" strategy for the Tokenizer and "Incremental Fit" for the Scaler.
2.  **Augmentation**:
    *   `src/data/augmentation/geometric.py`: Implement `RandomRotate`, `RandomScale`.
    *   `src/data/augmentation/signal.py`: Implement `TimeMask`, `Jitter`.
    *   `src/data/augmentation/text.py`: Implement `TokenMasking`.
3.  **Advanced Engine Features**:
    *   `src/engine/runners/deep_learning.py`: Add **AMP** (Mixed Precision), **Gradient Clipping**, and **Model EMA**.
    *   `src/engine/scheduler.py`: Implement `LinearWarmup` and `CosineDecay`.
4.  **Verification (Test)**:
    *   Enable augmentations in YAML. Verify training is slower but more robust.
    *   Verify `artifacts/` are created in the data folder.
5.  **Documentation**:
    *   Update `docs/architecture.md` to explain the Global Preprocessing State and Artifacts.

#### Increment 4: The "Lego" Modeling Kit (Complex Architectures)
*Goal: Implement the Graph/Transformer logic and the "Dry Run" builder.*

1.  **Complex Layers**:
    *   `src/modeling/layers/common/`: Implement `graph.py` (GCN), `attention.py` (MultiHead), `embeddings.py`.
    *   `src/modeling/layers/functional.py`: Implement `Permute`, `View`.
    *   `src/modeling/layers/combiners.py`: Implement `ParallelConcat`, `AttentionFusion`.
2.  **Composite Blocks**:
    *   `src/modeling/layers/blocks/`: Implement `stgcn.py`, `conformer.py`, `transformer.py`.
3.  **Advanced Builder**:
    *   `src/modeling/builder.py`: Implement the **Dry Run** logic to auto-calculate `input_dim` and construct the DAG.
4.  **Verification (Test)**:
    *   Switch config to use `STGCN` + `Transformer`.
    *   Run the baseline training. Verify the complex model initializes and trains without shape errors.
5.  **Documentation**:
    *   Update `docs/adding_modules.md` with examples of the new Blocks and Meta-Architecture.

#### Increment 5: Orchestration & Clustering
*Goal: Add support for Sweeps and Unsupervised Learning.*

1.  **Clustering**:
    *   `src/modeling/models/clustering/`: Implement `kmeans.py`, `gmm.py`.
    *   `src/engine/runners/clustering.py`: Implement the offline fitting runner.
2.  **Orchestration**:
    *   `scripts/sweep.py`: Implement the sweep runner with interactive interrupts.
    *   `src/core/distributed.py`: Implement multi-GPU primitives (if applicable).
3.  **Verification (Test)**:
    *   Run a mini-sweep of 2 configs.
4.  **Documentation**:
    *   Update `README.md` with instructions on running Sweeps and Clustering.

#### Increment 6: Inference & Visualization (The "Product")
*Goal: Usability outside training.*

1.  **Inference**:
    *   `src/inference/predictor.py`: Standalone class to load model + artifacts and predict on raw data.
    *   `src/inference/export.py`: ONNX export logic.
2.  **Visualization**:
    *   `src/visualization/plotter.py`: Skeleton rendering.
    *   `src/visualization/gif_maker.py`: Batch-to-GIF conversion.
3.  **Verification (Test)**:
    *   Export the trained model to ONNX.
    *   Generate a GIF of the model's predictions vs ground truth.
4.  **Documentation**:
    *   Update `docs/deployments/` with ONNX export guides.
    *   Update `docs/api_reference.md` with final class structures.

---

### 11. Old Implementation Roadmap (Waterfall) -- do not delete

**Phase 0: Project Setup & Environment**
*Goal: Initialize the repository, dependency management, and documentation standards.*

1.  **Environment Setup**: Create `pyproject.toml`. Define dependencies (PyTorch, OmegaConf, Pytest, etc.) and build system.
    *   *Action:* Define `[project]` dependencies and `[tool.pytest.ini_options]`.
2.  **Documentation**: Create `README.md`. Document installation steps, directory structure overview, and the "Test First" philosophy.
3.  **Version Control**: Create `.gitignore`. Exclude `experiments/`, `data/`, `__pycache__`, and `.pytest_cache`.
4.  **Python Path**: Configure the environment to ensure `src` and `tests` are discoverable.
    *   *Action:* Use `pip install -e .` (Editable Install) defined in `pyproject.toml`.

**Phase 1: Core Infrastructure (TDD)**
*Goal: Establish the configuration, registry, and file system utilities.*

1.  **Test Registry**: Create `tests/core/test_registry.py`. Define a dummy class, register it, and assert retrieval works.
    *   *Implement:* `src/core/registry.py`.
2.  **Test Config**: Create `tests/core/test_config.py`. Define Pydantic models, load a sample YAML, and test CLI overrides.
    *   *Implement:* `src/core/config_parser.py`.
3.  **Test IO Manager**: Create `tests/core/test_io_manager.py`. Test path creation and artifact folder structure generation.
    *   *Implement:* `src/core/io_manager.py`.
4.  **Test System Utils**: Create `tests/core/test_system.py`. Mock OS calls to verify priority setting.
    *   *Implement:* `src/core/system.py`.
5.  **Test Distributed**: Create `tests/core/test_distributed.py`. Mock `torch.distributed` to verify `is_main_process` and `reduce_dict` logic without a GPU cluster.
    *   *Implement:* `src/core/distributed.py`.

**Phase 2: Data Pipeline (TDD)**
*Goal: Ensure data is loaded, augmented, and normalized correctly before touching the GPU.*

1.  **Test Augmentation**: Create `tests/data/test_augmentation.py`. Test `RandomScale` (input 1s -> output 2s) and `TimeMask` (zeros).
    *   *Implement:* `src/data/augmentation/geometric.py`, `signal.py`, `text.py`.
2.  **Test Preprocessing**: Create `tests/data/test_preprocessing.py`.
    *   **Test Global Persistence**: Verify that if `preprocessor_state.json` exists in the data folder, the system loads it instead of refitting. If missing, it fits and saves it there.
    *   **Test Scaler**: Create multiple dummy Parquet shards. Verify `StandardScaler` iterates over all shards, uses `partial_fit` to update state, and results in the correct global Mean/Std without loading all shards simultaneously.
    *   **Test Tokenizer**: Verify the tokenizer uses PyArrow to extract *only* the text column from all shards (ignoring heavy keypoint columns), aggregates them into memory, and successfully trains the BPE model.
    *   *Implement:* `src/data/preprocessing.py`.
3.  **Test Data IO**: Create `tests/data/test_io.py`. Create a dummy Parquet file. Test `ParquetDataset` loading, caching strategy, and shape.
    *   **Test Sampler**: Test `HybridBucketSampler`. Verify it respects both `max_physical_batch` and `max_vram_tokens` limits when yielding indices.
    *   *Implement:* `src/data/io.py` and `loader.py`.

**Phase 3: Modeling & Builder (TDD)**
*Goal: Verify the "Lego" blocks connect and the "Dry Run" initialization works.*

1.  **Test Atomic & Functional**: Create `tests/modeling/test_layers.py`. Test `atomic.py` wrappers (ensure args pass through) and `functional.py` (Permute/View shapes).
    *   *Implement:* `src/modeling/layers/atomic.py`, `functional.py`.
2.  **Test Common Components**: Create `tests/modeling/test_common.py`. Test `GraphConv` (adjacency multiplication) and `PositionalEncoding` (shape/values).
    *   *Implement:* `src/modeling/layers/common/graph.py`, `attention.py`, `embeddings.py`.
3.  **Test Combiners**: Create `tests/modeling/test_combiners.py`. Test `ParallelConcat` (merging tensors) and `AttentionFusion` (weighted sum). Verify dimension matching logic.
    *   *Implement:* `src/modeling/layers/combiners.py`.
4.  **Test Blocks**: Create `tests/modeling/test_blocks.py`. Test `STGCNBlock`, `ConformerBlock`, and `TransformerBlock` forward pass shapes.
    *   *Implement:* `src/modeling/layers/blocks/stgcn.py`, `conformer.py`, `transformer.py`.
5.  **Test Clustering**: Create `tests/modeling/test_clustering.py`. Test `KMeans` and `GMM` initialization and shape of cluster centers/labels.
    *   *Implement:* `src/modeling/models/clustering/kmeans.py`, `gmm.py`.
6.  **Test Builder (Dry Run)**: Create `tests/modeling/test_builder.py`. Define a YAML config with `input_dim: auto`. Assert model builds and runs a forward pass on CPU.
    *   *Implement:* `src/modeling/meta_arch.py` and `builder.py`.

**Phase 4: Engine & Logic (TDD)**
*Goal: Build the training loop components in isolation before integration.*

1.  **Test Task Adapter**: Create `tests/engine/test_task_adapter.py`. 
    *   **Mapping**: Mock a batch dict. Assert adapter extracts correct keys.
    *   **Decoding**: Feed dummy logits (e.g., indices for "hello"). Assert `adapter.decode()` returns `["hello"]`.
    *   *Implement:* `src/engine/task_adapter.py`.
2.  **Test Scheduler**: Create `tests/engine/test_scheduler.py`. Step through a scheduler, assert values change as expected (warmup/decay).
    *   *Implement:* `src/engine/scheduler.py`.
3.  **Test Checkpointer**: Create `tests/engine/test_checkpointer.py`. Save a dummy state dict, load it back, assert equality.
    *   *Implement:* `src/engine/checkpointer.py`.
4.  **Test Callbacks**: Create `tests/engine/test_callbacks.py`. Simulate an OOM error or KeyboardInterrupt and assert callback triggers.
    *   *Implement:* `src/engine/callbacks.py`.
5.  **Test Metrics**: Create `tests/evaluation/test_metrics.py`. Test BLEU/RMSE on known inputs.
    *   *Implement:* `src/evaluation/metrics.py` and `dispatcher.py`.
5.  **Test Runner (Integration)**: Create `tests/engine/test_runner.py`.
    *   **Test Accumulation**: Run with `effective_batch_size=32` and `max_physical_batch=8`. Assert optimizer steps every 4 batches.
    *   **Test OOM Recovery**: Mock `model.forward` to raise `OutOfMemoryError` once. Assert runner catches it, reduces batch size, and continues.
    *   *Implement:* `src/engine/runners/base.py`, `deep_learning.py`, `clustering.py`, `callbacks.py`, `distributed.py`, `logger.py`.

**Phase 5: Inference, Visualization & Entry Points**
*Goal: Finalize the user-facing scripts and debugging tools.*

1.  **Test Visualization**: Create `tests/visualization/test_plotter.py`. Pass a dummy skeleton array. Assert it generates a valid Figure/Image.
    *   *Implement:* `src/visualization/plotter.py`.
2.  **Test GIF Maker**: Create `tests/visualization/test_gif_maker.py`. Pass a batch of skeleton sequences. Assert it generates a valid `.gif` file or byte stream.
    *   *Implement:* `src/visualization/gif_maker.py`.
3.  **Test Inference**: Create `tests/inference/test_predictor.py`. Load saved artifacts from Phase 4 test. Run prediction.
    *   *Implement:* `src/inference/predictor.py`.
4.  **Test Export**: Create `tests/inference/test_export.py`. Convert the trained model to ONNX. Verify the ONNX model accepts the same input shapes.
    *   *Implement:* `src/inference/export.py`.
5.  **Final Integration**:
    *   *Implement:* `scripts/train.py` and `scripts/sweep.py`.
    *   *Verify:* Run a full end-to-end sweep with a minimal config.