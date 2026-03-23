# Implementation Details

### File Structure
```text
📁 universal-ml-v4  // Project Root
  📁 config  // YAML Configuration Templates
    📄 defaults.yaml  // Base configuration with all default values
  📁 docs  // Project Documentation
  📁 scripts  // Entry points for execution
    📄 train.py  // Single-job entry point
    📄 sweep.py  // Multi-job orchestrator
    📁 benchmarks  // Hardware bottleneck testing scripts
      📄 cpu_throughput.py  // Measures DataLoader speed without model
      📄 aug_strategy_compare.py  // Compares CPU vs GPU augmentation throughput
  📁 src  // Source Code
    📁 core  // Core Infrastructure
      📄 config.py  // Pydantic models and OmegaConf integration
      📄 registry.py  // Component registration system
      📄 io.py  // Path management and artifact storage
      📄 system.py  // Windows priority, GC, and hardware utils
      📄 block.py  // Abstract Block Interface
      📄 types.py  // Data Proteins: Standard envelopes for Sample, Batch, and Metadata.
    📁 data  // Data Pipeline
      📁 processors  // Offline Raw -> Arrow Converters
        📄 base.py  // AbstractDataProcessor
        📄 asl.py  // ASL-specific Parquet processor
        📄 validator.py  // Data Integrity Validator (NaN checks, Shape checks)
      📁 adapters  // Runtime Arrow -> Tensor Mappers
        📄 base.py  // AbstractDataAdapter
        📄 runtime.py  // Generic Runtime Adapter (Configurable)
      📁 augmentation  // Data Augmentation Modules
        📄 geometric.py  // Rotation, Scaling, Mirroring
        📄 signal.py  // Noise, Masking, Jitter
        📄 text.py  // Token Masking, Word Dropout
      📄 loader.py  // DataLoader, Samplers, and CollateFn
      📄 scan.py  // ScanJob logic (Stats & Vocab)
      📄 tokenizer.py  // HuggingFace Tokenizer Wrapper
      📄 scaler.py  // Streaming Welford Scaler
      📁 blocks  // Reusable Data Cells
        📄 sources.py  // FileSource, LegacySource
        📄 sinks.py  // ArrowSink
        📄 processing.py  // ASLMetadata, MediaPipePose
        📄 loader.py  // RuntimeLoaderBlock
        📄 probe.py  // ThroughputProbeBlock
        📄 text.py  // SmolLMTokenizerBlock
        📄 normalization.py  // WelfordScalerBlock
    📁 model  // Modeling Engine
      📄 builder.py  // Dry-Run Builder & Meta-Architectures
      📁 layers  // Reusable Neural Blocks
        📄 common.py  // Atomic layers and wrappers
        📄 blocks.py  // Composite blocks (STGCN, Transformer)
      📄 losses.py  // Loss Registry & Factory
      📄 metrics.py  // Metric Registry & Implementations
    📁 engine  // Training Loop & Logic
      📁 runners  // Execution Runners
        📄 base.py  // AbstractRunner
        📄 deep_learning.py  // PyTorch Training Loop
      📄 callbacks.py  // EarlyStopping, Checkpointing
      📄 logger.py  // Tensorboard/WandB abstraction
      📄 scheduler.py  // LR and Parameter Schedulers
    📁 execution  // Job Orchestration
      📄 queue.py  // JobQueue and Dependency Resolution
    📁 inference  // Inference & Export
      📄 predictor.py  // Standalone Inference Class
      📄 export.py  // ONNX/TorchScript Export
    📁 visualization  // Visual Debugging Tools
      📄 plotter.py  // Matplotlib/OpenCV Rendering
      📄 gif_maker.py  // Batch to GIF converter
  📁 tests  // Test Suite (Mirrors src)
    📁 core  // Tests for Core
    📁 data  // Tests for Data
    📁 model  // Tests for Modeling
    📁 engine  // Tests for Engine
    📁 inference  // Tests for Inference
    📁 visualization  // Tests for Visualization
📁 data [GHOST]  // Global Data Store (External Example)
  📁 asl_dataset  // Example Dataset Root
    📁 raw  // Raw Parquet Shards
      📄 train_001.parquet  // Example Raw File
    📁 processed  // Generated Artifacts
      📄 dataset.arrow  // Memory-Mapped Cache
      📄 manifest.json  // Metadata (Shapes, Dtypes)
      📄 stats.json  // Global Mean/Std
      📄 vocab.json  // Trained Tokenizer
📁 experiments [GHOST]  // Experiment Artifacts (External Example)
  📁 run_2023-10-27_baseline  // Example Run Folder
    📄 config_resolved.yaml  // Final Config Snapshot
    📁 checkpoints  // Saved Models
      📄 best_val_loss.ckpt  // Best Model
    📁 logs  // Tensorboard Logs
    📄 sanity_check.gif  // Visual Debugger Output
```

### Module Specifications
#### Module: Configuration Manager
Manages the loading, validation, and merging of configuration files using Pydantic and OmegaConf. Supports variable interpolation.

**Related Files:** `src/core/config.py`

**Lifecycle:**
- **Init**: `__init__()`: Initialize the Config Manager. Set up default paths.
- **Process**: `load_config(config_path: str, overrides: list[str] = None) -> Config`: 1. Load YAML.
2. Merge CLI overrides.
3. Resolve variable interpolation (e.g. ${system.root}).
4. Validate against Pydantic model.
- **Updates**:
  - `export_schema`: Generate JSON Schema for UI integration.

**Helpers:**
- `_resolve_interpolation`: Recursively replace ${key} with values from the config itself.

**Test Scenarios:**
- **load_valid_yaml**: Load a valid YAML file. (Expect: Success. Config object populated.)
- **nested_override**: Override `model.layers.0.dim=128` via CLI. (Expect: Deeply nested value is updated correctly.)
- **variable_interpolation**: Config has `root: /tmp` and `path: ${root}/data`. Load it. (Expect: `path` resolves to `/tmp/data`.)
- **validation_error**: Load config with string where int is expected (e.g., `lr: 'fast'`). (Expect: Raise Pydantic ValidationError.)
- **missing_required_field**: Load config missing a required field (e.g., `data.path`). (Expect: Raise ValidationError.)
- **export_json_schema**: Call export_schema(). (Expect: Valid JSON file created at output path.)

#### Module: Universal Registry
A central singleton for component registration. Enforces uniqueness to prevent accidental overwrites.

**Related Files:** `src/core/registry.py`

**Lifecycle:**
- **Init**: `__init__()`: Initialize registries.
- **Process**: `get(registry_name: str, key: str) -> Type`: Retrieve class.
- **Updates**:
  - `register`: Register class. Raise error if name exists and exist_ok=False.

**Helpers:**
- `list_keys`: Return all registered names (for debugging/UI).

**Test Scenarios:**
- **duplicate_registration_error**: Register 'MyClass' twice. (Expect: Raise RegistryError on second attempt.)
- **auto_discovery**: Point to a dummy package. (Expect: Modules are imported and decorators run.)
- **get_missing_key**: Try to get 'NonExistentClass'. (Expect: Raise KeyError with helpful message.)
- **list_registry_keys**: Register A and B. Call list_keys. (Expect: Return ['A', 'B'].)

#### Module: Abstract Block Interface
The base class for all Data Pipeline Cells. Defines the contract for initialization, processing, and state management.

**Related Files:** `src/core/block.py`

**Lifecycle:**
- **Init**: `__init__(config: Dict)`: Store the configuration. Validate it against the Block's specific Pydantic model if needed.
- **Process**: `process(data: Any) -> Any`: Abstract method. Transform input data and return output.
- **Updates**:
  - `get_state`: Return any learnable state (e.g., vocab, mean/std). Default returns empty dict.
  - `load_state`: Load learnable state.

**Test Scenarios:**
- **instantiate_abstract**: Try to instantiate the base Block class directly. (Expect: Raise TypeError (Abstract class).)

#### Module: File Source Block
A concrete Data Cell that iterates over files matching a pattern. Ensures deterministic order.

**Related Files:** `src/data/blocks/sources.py`

**Lifecycle:**
- **Init**: `__init__(config: Dict)`: Config must contain `path` and `glob_pattern`. Initialize the file iterator.
- **Process**: `process(data: Any = None) -> Iterator[Dict]`: Yields a dictionary `{'path': str, 'metadata': dict}` for each file found.

**Helpers:**
- `_scan_directory`: Helper to perform the glob scan. MUST sort the results to ensure determinism.

**Test Scenarios:**
- **scan_files**: Point to a temp directory with 3 dummy files. (Expect: Yield 3 items with correct paths.)
- **empty_directory**: Point to an empty directory. (Expect: Yield nothing (empty iterator).)
- **glob_filtering**: Dir has 'a.txt' and 'b.jpg'. Pattern is '*.txt'. (Expect: Yield only 'a.txt'.)
- **determinism_check**: Create files 'b.txt', 'a.txt'. Scan. (Expect: Yield 'a.txt' then 'b.txt' (Sorted).)

#### Module: Arrow Sink Block
Writes data to Arrow. Enforces schema consistency and supports chunked writing.

**Related Files:** `src/data/blocks/sinks.py`

**Lifecycle:**
- **Init**: `__init__(config: Dict)`: Config: `output_path`, `schema`. Open writer.
- **Process**: `process(data: Dict) -> None`: Validate data keys match schema. Add to buffer.
- **Updates**:
  - `close`: Flush buffer and close file.

**Helpers:**
- `_validate_item`: Check if item keys match expected schema.

**Test Scenarios:**
- **schema_mismatch**: Sink expects {'a', 'b'}. Receive {'a', 'c'}. (Expect: Raise ValueError or SchemaError.)
- **write_read_cycle**: Write 10 items. Close. Open file with PyArrow. (Expect: File contains 10 rows with correct data.)
- **flush_on_close**: Write items but don't fill chunk. Call close(). (Expect: Data is flushed to disk.)

#### Module: Tokenizer Block
Wraps a HuggingFace Tokenizer to convert text strings into integer token IDs.

**Related Files:** `src/data/blocks/text.py`

**Lifecycle:**
- **Init**: `__init__(config: Dict)`: Config: `model_name` (e.g., 'HuggingFaceTB/SmolLM-135M'). Load tokenizer.
- **Process**: `process(text: str) -> List[int]`: Tokenize input text. Return list of token IDs.
- **Updates**:
  - `get_state`: Return `{'vocab_size': N, 'model_name': str}`.

**Test Scenarios:**
- **tokenize_string**: Input 'Hello world'. (Expect: Return list of integers.)
- **vocab_size_check**: Call get_state(). (Expect: Return correct vocab size for the model.)

#### Module: Welford Scaler Block
Implements Welford's Online Algorithm to compute Mean and Std Dev of streaming tensors, and normalizes them.

**Related Files:** `src/data/blocks/normalization.py`

**Lifecycle:**
- **Init**: `__init__(config: Dict)`: Config: `feature_dim`. Initialize mean=0, m2=0, count=0 tensors.
- **Process**: `process(tensor: torch.Tensor) -> torch.Tensor`: 1. Update running stats (mean, m2, count) with input tensor.
2. Normalize input using current stats: `(x - mean) / std`.
3. Return normalized tensor.
- **Updates**:
  - `get_state`: Return `{'mean': tensor, 'std': tensor, 'count': int}`.
  - `load_state`: Load pre-computed stats (e.g., for inference).

**Helpers:**
- `_update_stats`: Apply Welford's update formula.

**Test Scenarios:**
- **normalization_accuracy**: Feed [1, 2, 3]. Check if final mean is 2 and std is 1. (Expect: Mean/Std match numpy calculation.)
- **state_persistence**: Save state, create new block, load state. (Expect: New block normalizes exactly like the old one.)

#### Module: ASL Metadata Block
Parses ASL Citizen dataset CSVs to associate video files with gloss labels and split information.

**Related Files:** `src/data/blocks/processing.py`

**Lifecycle:**
- **Init**: `__init__(config: Dict)`: Config: `csv_path`, `video_root`. Load CSV into pandas DataFrame.
- **Process**: `process(data: Any = None) -> Iterator[Dict]`: Yields `{'video_path': str, 'gloss': str, 'split': str, 'signer_id': str}` for each row in CSV.

**Test Scenarios:**
- **parse_csv**: Load a dummy CSV with 2 rows. (Expect: Yield 2 dictionaries with correct fields.)
- **missing_video_check**: If config `check_exists=True`, verify it skips missing files. (Expect: Yield only existing files.)

#### Module: MediaPipe Pose Block
Extracts holistic keypoints (Pose, Hands, Face) from video files using MediaPipe.

**Related Files:** `src/data/blocks/processing.py`

**Lifecycle:**
- **Init**: `__init__(config: Dict)`: Config: `model_complexity`, `static_image_mode`. Initialize MediaPipe Holistic solution.
- **Process**: `process(video_path: str) -> Dict`: 1. Open video with OpenCV.
2. For each frame, run MediaPipe.
3. Extract 86 keypoints (x, y, z, vis).
4. Return `{'keypoints': Tensor, 'fps': float}`.

**Helpers:**
- `_extract_frame_landmarks`: Convert MediaPipe result object to numpy array.

**Test Scenarios:**
- **process_dummy_video**: Run on a 1-second black video. (Expect: Return Tensor of shape (Frames, 86, 4).)
- **handle_corrupt_video**: Run on a non-video file. (Expect: Raise VideoError or return None (depending on config).)

#### Module: Legacy V3 Source Block
Adapts existing V3 Arrow files to the V4 Block interface. Acts as a Source that yields samples directly from the old format.

**Related Files:** `src/data/blocks/sources.py`

**Lifecycle:**
- **Init**: `__init__(config: Dict)`: Config: `arrow_path`. Open the Arrow file (memory mapped).
- **Process**: `process(indices: List[int] = None) -> Iterator[Dict]`: If indices provided, yield those rows. Else yield all. Convert V3 flat schema to V4 nested dict on the fly.
- **Updates**:
  - `__len__`: Return total rows in Arrow file.

**Test Scenarios:**
- **read_v3_schema**: Mock a V3 Arrow table (flattened cols). (Expect: Yields V4 dict `{'keypoints': ..., 'text': ...}`.)

#### Module: Runtime Loader Block
Wraps a Source Block and an Adapter into a PyTorch DataLoader. Handles collation, batching, and multi-processing.

**Related Files:** `src/data/blocks/loader.py`

**Lifecycle:**
- **Init**: `__init__(source_block: Block, adapter: Adapter, config: Dict)`: Config: `batch_size`, `num_workers`. Constructs a Dataset from source+adapter.
- **Process**: `process() -> Iterator[Batch]`: Yields batched tensors (on CPU).

**Helpers:**
- `collate_fn`: Pad sequences to max length in batch. Stack tensors.

**Test Scenarios:**
- **integration_batching**: Source yields 10 items. Adapter transforms them. Batch size 4. (Expect: Yield 3 batches of tensors.)

#### Module: Model Builder & Dry-Run Engine
Constructs PyTorch models from configuration. Supports both Sequential and Graph (DAG) topologies. Performs 'Dry Runs' to resolve 'auto' dimensions.

**Related Files:** `src/model/builder.py`

**Lifecycle:**
- **Init**: `__init__()`: Initialize the builder.
- **Process**: `build_model(config: Dict, input_shape: Tuple) -> nn.Module`: Main entry point. Detects topology. Runs dry-run. Handles 'load_weights_from' and 'freeze' logic.

**Helpers:**
- `_resolve_auto_dim`: Replace 'auto' strings in config with actual integers from current_shape.
- `_load_partial_weights`: Load state dict, filtering out keys that match 'exclude' patterns.
- `_freeze_layers`: Set requires_grad=False for layers matching patterns.

**Test Scenarios:**
- **build_linear_stack**: Config: Linear(10->auto) -> Linear(auto->5). Input shape (B, 10). (Expect: Model builds successfully. First layer in=10, Second layer in=output of first.)
- **dry_run_shape_mismatch**: Config defines layer expecting 3D input, but previous layer outputs 2D. (Expect: Raise ShapeError during build time (before training).)
- **diamond_topology**: Input -> Split to A and B -> Merge (Concat) -> Output. (Expect: Graph builds and forward pass works with correct output shape.)
- **head_surgery**: Load weights but exclude 'final_layer'. (Expect: Model loads, 'final_layer' has random initialization, others have loaded weights.)
- **freeze_layers**: Config: freeze=['encoder']. (Expect: Encoder parameters have requires_grad=False.)

#### Module: Layer Library
A collection of reusable neural network blocks (STGCN, Transformer, etc.). Strictly enforces (B, T, V, C) input format for Spatio-Temporal data.

**Related Files:** `src/model/layers/common.py`, `src/model/layers/blocks.py`

**Lifecycle:**
- **Init**: `__init__(config: Dict)`: Standard PyTorch Module init. Config-driven arguments.
- **Process**: `forward(x: Tensor) -> Tensor`: Standard forward pass. Input expected: (Batch, Time, Nodes, Channels).

**Test Scenarios:**
- **instantiate_via_registry**: Use Registry.get('STGCNBlock') to create instance. (Expect: Success.)
- **shape_check_stgcn**: Pass input (B, T, V, C). (Expect: Output shape preserves B and T (depending on stride).)

#### Module: Loss Factory
Manages loss functions. Supports creating single losses or 'Composite Losses' (weighted sum of multiple losses) from config.

**Related Files:** `src/model/losses.py`

**Lifecycle:**
- **Init**: `__init__()`: Stateless factory.
- **Process**: `create(config: Dict) -> nn.Module`: If config is list/dict, create `CompositeLoss`. If string/single dict, create single loss via Registry.

**Helpers:**
- `CompositeLoss.forward`: Sum(weight_i * loss_i(preds, targets)).

**Test Scenarios:**
- **create_composite**: Config: {CrossEntropy: 1.0, MSE: 0.5}. (Expect: Returns a Module that computes weighted sum.)

#### Module: Metric Registry
Standard interface for evaluation metrics. Ensures all metrics accept the same (preds, targets) format.

**Related Files:** `src/model/metrics.py`

**Lifecycle:**
- **Init**: `__init__()`: Initialize internal counters (TP, FP, etc.).
- **Process**: `update(preds: Tensor, targets: Tensor) -> None`: Update internal state with batch results.
- **Updates**:
  - `compute`: Calculate final score and reset state.

**Test Scenarios:**
- **accuracy_calculation**: Update with 2 correct, 2 incorrect. Compute. (Expect: Return 0.5.)

#### Module: Deep Learning Runner
The core execution loop. Manages the training lifecycle, including setup, the epoch loop, validation, and teardown. Handles AMP and Gradient Accumulation.

**Related Files:** `src/engine/runners/base.py`, `src/engine/runners/deep_learning.py`

**Lifecycle:**
- **Init**: `__init__(config: Dict, device: str = 'cuda')`: Initialize the runner. Sets up the Model, Optimizer, Scheduler, and DataLoaders via the Registry and Config.
- **Process**: `run() -> None`: Execute the full training job. Loops over epochs, runs validation, and handles exceptions (saving state on crash).
- **Updates**:
  - `train_epoch`: Run a single training epoch. Returns aggregated metrics.
  - `validate`: Run validation loop. Returns metrics.

**Helpers:**
- `_run_batch`: Forward pass, loss computation, and (if train) backward pass with AMP/Accumulation.
- `_setup_components`: Instantiate Model, Optimizer, Scheduler, and Loaders from Config. Called during init.
- `_save_checkpoint`: Delegate to CheckpointManager.
- `_check_nan`: Check if loss is NaN or Inf. Raise error or return True to trigger recovery.

**Test Scenarios:**
- **one_step_training**: Run the runner for 1 epoch with 1 batch (Mock Data). (Expect: Loss decreases or stays finite. No crashes.)
- **amp_scaling**: Enable AMP in config. (Expect: GradScaler is initialized and used.)
- **gradient_accumulation**: Set accum_steps=4. Run 4 batches. (Expect: Optimizer.step() is called only once after the 4th batch.)
- **validation_loop**: Run validation phase. (Expect: Validation metrics are returned and logged.)
- **nan_handling**: Force model to output NaN loss. (Expect: Runner detects NaN and raises specific TrainingError (or attempts recovery).)

#### Module: Checkpoint Manager
Handles saving and loading of model artifacts. Supports 'Best' metric tracking, Auto-Resume, and Disk Cleanup.

**Related Files:** `src/engine/callbacks.py`

**Lifecycle:**
- **Init**: `__init__(run_dir: str, config: Dict)`: Initialize paths. Config defines metrics to track and `save_top_k`.
- **Process**: `save(runner: Runner, metrics: Dict, step: int) -> None`: Save `last.ckpt`. Check if metrics improved; if so, save `best_{metric}.ckpt`. Prune old checkpoints if exceeding top_k.
- **Updates**:
  - `load`: Load state dicts into the runner. Return the 'meta' dict (epoch, step, best_scores).

**Helpers:**
- `_cleanup_old_checkpoints`: Keep only the top K checkpoints for a given metric. Delete others.

**Test Scenarios:**
- **save_best_metric**: Save with val_loss=0.5 (best). Then save with val_loss=0.6 (worse). (Expect: best_val_loss.ckpt corresponds to the 0.5 state.)
- **auto_resume**: Save state. Create new manager. Load state. (Expect: Restored epoch and best_scores match.)
- **save_top_k_cleanup**: Config save_top_k=1. Save 3 times with improving metrics. (Expect: Only the single best file remains on disk.)
- **corrupt_checkpoint_recovery**: Corrupt last.ckpt (write garbage). Attempt load. (Expect: Raise CheckpointError (Runner should catch and restart or fail gracefully).)

#### Module: Unified Logger
Aggregates multiple logging backends (Console, TensorBoard, WandB) into a single interface. Resilient to backend failures.

**Related Files:** `src/engine/logger.py`

**Lifecycle:**
- **Init**: `__init__(log_dir: str, config: Dict)`: Initialize active backends based on config.
- **Process**: `log_metrics(metrics: Dict, step: int) -> None`: Dispatch metrics to all active backends. Catch and log exceptions from individual backends without crashing.
- **Updates**:
  - `log_hyperparams`: Log configuration parameters.

**Test Scenarios:**
- **multi_backend_dispatch**: Configure Console and TensorBoard. Log a metric. (Expect: Metric appears in stdout and TB event file.)
- **backend_failure_resilience**: Mock a backend to raise Exception on log. (Expect: Logger catches exception, logs warning, and proceeds. Does NOT crash.)

#### Module: Job Scheduler
Orchestrates the execution of multiple jobs. Handles dependency resolution and graceful shutdowns.

**Related Files:** `src/execution/queue.py`

**Lifecycle:**
- **Init**: `__init__(queue_config: List[Dict])`: Load the list of job configurations.
- **Process**: `run_all() -> None`: Iterate through jobs. Resolve dependencies. Execute Runner. Handle KeyboardInterrupt.

**Helpers:**
- `_resolve_dependencies`: Replace strings like '${job_a.best_ckpt}' with actual file paths. Raise error if path missing.

**Test Scenarios:**
- **sequential_execution**: Queue 2 dummy jobs. (Expect: Job 1 runs, then Job 2 runs.)
- **dependency_resolution**: Job 2 depends on Job 1's output. (Expect: Job 2 receives the correct path from Job 1.)
- **missing_dependency_fail_fast**: Job 2 depends on Job 1, but Job 1 failed to produce artifact. (Expect: Job 2 is not started. Scheduler raises DependencyError.)
- **keyboard_interrupt_handling**: Simulate Ctrl+C during Job 1. (Expect: Job 1 saves 'interrupted.ckpt'. Job 2 is skipped. Scheduler exits cleanly.)

#### Module: Inference Predictor
A high-level interface for running inference. Loads a checkpoint, reconstructs the model and data processing pipeline, and decodes outputs.

**Related Files:** `src/inference/predictor.py`

**Lifecycle:**
- **Init**: `__init__(checkpoint_path: str, device: str = 'cpu', top_k: int = 1)`: 1. Load checkpoint.
2. Extract 'config' from checkpoint.
3. Re-instantiate Model and Tokenizer using Registry.
4. Load state dicts.
5. Set model to eval mode and move to device.
- **Process**: `predict_batch(raw_inputs: List[Any]) -> List[str]`: 1. Preprocess batch.
2. Collate and move to device.
3. Run model.forward().
4. Decode logits.

**Helpers:**
- `_decode_tokens`: Convert token IDs back to string using the Tokenizer.
- `_preprocess_single`: Apply the validation-time preprocessing chain.

**Test Scenarios:**
- **load_checkpoint**: Load a dummy checkpoint file. (Expect: Model and Tokenizer are initialized correctly.)
- **predict_batch_mixed**: Pass a batch of 2 inputs (one short, one long). (Expect: Return list of 2 decoded strings.)
- **empty_batch**: Pass empty list. (Expect: Return empty list.)
- **device_placement**: Init with device='cpu'. Check model parameters. (Expect: All parameters are on CPU.)

#### Module: Model Exporter
Utilities to export PyTorch models to optimized formats like ONNX, handling dynamic axes for variable sequence lengths.

**Related Files:** `src/inference/export.py`

**Lifecycle:**
- **Init**: `__init__()`: Stateless utility class.
- **Process**: `to_onnx(model: nn.Module, dummy_input: Tensor, output_path: str, opset_version: int = 11) -> None`: Trace the model. Configure `dynamic_axes` for batch_size (dim 0) and time (dim 1). Save to output_path.

**Test Scenarios:**
- **export_dynamic_axes**: Export model with dummy input (1, 10, 86, 3). Load ONNX and run with (1, 20, 86, 3). (Expect: ONNX Runtime accepts the different shape without error.)

#### Module: Visual Plotter
Handles drawing of skeletal keypoints on images/canvases. Supports confidence thresholding, color coding, and coordinate denormalization.

**Related Files:** `src/visualization/plotter.py`

**Lifecycle:**
- **Init**: `__init__(config: Dict = None)`: Config: `connections` (skeleton), `colors` (left/right hand), `confidence_threshold` (float), `resolution` (h, w).
- **Process**: `draw_pose(keypoints: Tensor, canvas: np.ndarray = None) -> np.ndarray`: 1. If canvas is None, create black canvas using resolution.
2. Denormalize keypoints (-1..1 -> 0..W).
3. Draw lines and dots. If keypoint[3] (visibility) < threshold, skip it.

**Helpers:**
- `_denormalize`: Map normalized coordinates to pixel values based on canvas shape.

**Test Scenarios:**
- **draw_with_threshold**: Pass keypoints where half have visibility 0.0. (Expect: Only high-confidence points are drawn on the canvas.)
- **denormalization_logic**: Input point (0.0, 0.0) with canvas 100x100. (Expect: Plots at pixel (50, 50) (assuming center origin) or (0,0) depending on convention. Verify mapping.)
- **color_coding**: Check pixel colors for left hand indices. (Expect: Pixels match the 'left_hand_color' config.)

#### Module: GIF Maker
Compiles a sequence of images into an animated GIF, with optional text overlay.

**Related Files:** `src/visualization/gif_maker.py`

**Lifecycle:**
- **Init**: `__init__()`: Stateless utility.
- **Process**: `create_gif(frames: List[np.ndarray], output_path: str, fps: int = 10, text: str = None) -> None`: 1. If text provided, draw it on top-left of every frame using OpenCV/PIL.
2. Save frames as GIF.

**Test Scenarios:**
- **save_gif_with_text**: Pass frames and text 'Hello'. (Expect: GIF created, text is visible in frames.)

#### Module: Geometric Augmentation
Applies spatial transformations (Rotation, Scaling) to pose keypoints. Supports vectorized batch processing.

**Related Files:** `src/data/augmentation/geometric.py`

**Lifecycle:**
- **Init**: `__init__(config: Dict)`: Config: `rotation_range` (degrees), `scale_range` (factor).
- **Process**: `forward(keypoints: Tensor) -> Tensor`: Input: (B, T, V, C) or (T, V, C). Apply random rotation matrix and scaling factor. If Batch, apply different random params per sample.

**Test Scenarios:**
- **batch_diversity**: Pass batch of 2 identical samples. Apply augmentation. (Expect: Outputs are different (different random seeds per item).)

#### Module: Signal Augmentation
Applies signal-level noise and masking to keypoints.

**Related Files:** `src/data/augmentation/signal.py`

**Lifecycle:**
- **Init**: `__init__(config: Dict)`: Config: `noise_std`, `mask_prob`.
- **Process**: `forward(keypoints: Tensor) -> Tensor`: Add Gaussian noise. Randomly set some frames/joints to zero (Masking).

**Test Scenarios:**
- **add_noise**: Pass zero tensor with noise_std=0.1. (Expect: Output tensor is non-zero.)
- **masking_statistics**: Run with mask_prob=0.5 on large tensor. (Expect: Approximately 50% of values are zeroed (within statistical margin).)

#### Module: Text Augmentation
Applies augmentation to token sequences (Word Dropout, Token Masking). Preserves special tokens.

**Related Files:** `src/data/augmentation/text.py`

**Lifecycle:**
- **Init**: `__init__(config: Dict)`: Config: `word_dropout_prob`, `special_token_ids` (list of ints to preserve).
- **Process**: `forward(token_ids: List[int]) -> List[int]`: Randomly replace tokens with <UNK> or remove them. NEVER touch tokens in `special_token_ids`.

**Test Scenarios:**
- **word_dropout**: Input list of 10 tokens. Prob 0.5. (Expect: Output list has fewer items or UNK tokens.)
- **preserve_special_tokens**: Input includes [CLS] token ID. Prob 1.0 (drop everything). (Expect: [CLS] token remains in output, others are dropped.)

#### Module: Dataset Scan Job
A standalone process that iterates over the dataset to compute global statistics (Mean/Std) and train the Tokenizer.

**Related Files:** `src/data/scan.py`

**Lifecycle:**
- **Init**: `__init__(config: Dict)`: Config: `source_path`, `output_dir`.
- **Process**: `run() -> None`: 1. Initialize SourceBlock.
2. Initialize WelfordScaler and Tokenizer.
3. Iterate ALL items in source.
4. Update Scaler/Tokenizer state.
5. Save `stats.json` and `vocab.json` to output_dir.

**Test Scenarios:**
- **full_scan**: Run on a dummy source with 10 items. (Expect: stats.json and vocab.json are created.)

#### Module: Train Script (CLI)
The entry point for single-job training. Handles CLI args, config merging, and global seed setting.

**Related Files:** `scripts/train.py`

**Lifecycle:**
- **Init**: `main()`: 1. Parse CLI args (config path, overrides).
2. Call _setup_reproducibility.
3. Load Config.
4. Instantiate Runner.
5. Call runner.run().
- **Process**: `_parse_args() -> Namespace`: Handle standard flags (--config, --resume) and capture variable length overrides (dot-list).

**Helpers:**
- `_setup_reproducibility`: Set seeds for random, numpy, and torch. Configure deterministic algorithms if enabled.

**Test Scenarios:**
- **cli_invocation**: Invoke with --help. (Expect: Print usage info.)
- **override_application**: Invoke with `model.dim=128`. Check loaded config. (Expect: Config object reflects the overridden value.)
- **seed_setting**: Run with seed=42. (Expect: torch.initial_seed() returns 42.)

#### Module: Sweep Script (CLI)
The entry point for multi-job sweeps. Parses a list of job configs and orchestrates them. Supports resuming.

**Related Files:** `scripts/sweep.py`

**Lifecycle:**
- **Init**: `main()`: 1. Parse CLI args.
2. Load Sweep Manifest.
3. Instantiate JobScheduler.
4. Call scheduler.run_all().
- **Process**: `_handle_interrupt(signum, frame) -> None`: Catch Ctrl+C. Pass signal to Scheduler to finish current job then stop.

**Helpers:**
- `_load_sweep_manifest`: Load YAML. Validate it is a list of job configs.
- `_filter_completed_jobs`: Check if job output directory exists and contains 'finished' marker. Remove from list if so.

**Test Scenarios:**
- **sweep_execution**: Run with a config containing 2 jobs. (Expect: Both jobs execute sequentially.)
- **partial_failure**: Job 1 fails. Job 2 depends on Job 1. (Expect: Scheduler skips Job 2 but logs the error.)
- **resume_skip_logic**: Job 1 is marked 'finished' on disk. Run sweep. (Expect: Job 1 is skipped, Job 2 starts immediately.)

#### Module: CPU Throughput Benchmark
Measures the data loading speed to identify bottlenecks before training. Reports detailed statistics and warns on low performance.

**Related Files:** `scripts/benchmarks/cpu_throughput.py`

**Lifecycle:**
- **Init**: `main()`: 1. Load Data Config.
2. Instantiate Loader.
3. Warmup loop.
4. Measurement loop.
- **Process**: `measure(loader: DataLoader, duration: int = 30) -> Dict[str, float]`: Run loop. Return {'mean_fps': float, 'std_fps': float, 'min_fps': float}.

**Test Scenarios:**
- **benchmark_run**: Run on dummy data. (Expect: Output dict contains mean, std, min.)
- **warmup_period**: Check if first 5 batches are excluded from stats. (Expect: Stats do not include initial startup latency.)
- **low_fps_warning**: Mock loader to be very slow (< 1 fps). (Expect: Script prints WARNING or exits with error code (depending on strict mode).)

#### Module: IO & Path Manager
Utilities for safe file path handling, directory creation, and atomic writes.

**Related Files:** `src/core/io.py`

**Lifecycle:**
- **Init**: `__init__()`: Stateless utility.
- **Process**: `ensure_dir(path: str) -> None`: Ensure the directory exists. Create if missing.

**Test Scenarios:**
- **create_nested_dir**: Pass a deep path 'a/b/c'. (Expect: Directory is created.)

#### Module: System Governance
Handles OS-specific optimizations (Windows Priority) and Hardware management (GC, VRAM).

**Related Files:** `src/core/system.py`

**Lifecycle:**
- **Init**: `__init__()`: Stateless utility.
- **Process**: `set_high_priority() -> None`: Set process priority to HIGH (Windows only).
- **Updates**:
  - `clear_gpu_memory`: Force GC and empty CUDA cache.

**Test Scenarios:**
- **priority_check**: Call set_high_priority. (Expect: No crash on Windows. Log warning on Linux.)

#### Module: Abstract Data Processor
Base class for Offline Processors that convert Raw Data to Arrow format.

**Related Files:** `src/data/processors/base.py`

**Lifecycle:**
- **Init**: `__init__(config: Dict)`: Store config.
- **Process**: `process(raw_path: str, output_path: str) -> None`: Abstract method. Convert raw data to Arrow.

#### Module: ASL Offline Processor
Converts raw Parquet shards (from ASL Citizen) into the optimized Arrow format used by the Runtime.

**Related Files:** `src/data/processors/asl.py`

**Lifecycle:**
- **Init**: `__init__(config: Dict)`: Config: `shard_pattern`.
- **Process**: `process(raw_dir: str, output_path: str) -> None`: 1. Glob all parquet shards.
2. Read each shard.
3. Filter/Clean metadata.
4. Write to single Arrow file (or chunked Arrow).

**Test Scenarios:**
- **convert_shards**: Input 2 dummy parquet files. (Expect: Output 1 merged Arrow file.)

#### Module: Data Integrity Validator
Checks the generated Arrow files for corruption, NaNs, or shape mismatches.

**Related Files:** `src/data/processors/validator.py`

**Lifecycle:**
- **Init**: `__init__(config: Dict)`: Config: `expected_shape`, `allow_nans`.
- **Process**: `validate(arrow_path: str) -> bool`: Iterate through the Arrow file and check constraints. Return True if valid.

**Test Scenarios:**
- **detect_nan**: Arrow file contains a NaN. (Expect: Return False (or raise Error).)

#### Module: Abstract Data Adapter
Base class for Runtime Adapters. Defines how a raw Arrow Row is converted to a Tensor Dict.

**Related Files:** `src/data/adapters/base.py`

**Lifecycle:**
- **Init**: `__init__(config: Dict)`: Store config.
- **Process**: `get_item(row: Dict) -> Dict[str, Tensor]`: Abstract. Transform row data to tensors.

#### Module: Runtime Data Adapter
The logic layer that maps Arrow rows to Tensors, applies the Tokenizer, Scaler, and Augmentations.

**Related Files:** `src/data/adapters/runtime.py`

**Lifecycle:**
- **Init**: `__init__(tokenizer: Tokenizer, scaler: Scaler, augmentations: List[nn.Module] = None, config: Dict)`: Inject dependencies and augmentation modules.
- **Process**: `get_item(row: Dict) -> Dict[str, Tensor]`: 1. Extract text -> Tokenize.
2. Extract keypoints -> Scale.
3. Apply Augmentations (if any).
4. Return dict.

**Test Scenarios:**
- **map_row_with_aug**: Input row. Adapter has GeometricAugmentation. (Expect: Output keypoints are transformed (rotated/scaled).)
- **map_row_clean**: Input row. No augmentations. (Expect: Output keypoints match input (normalized).)

#### Module: DataLoader Logic (Samplers/Collate)
Logic for batching and stitching samples.

**Related Files:** `src/data/loader.py`

**Lifecycle:**
- **Init**: `__init__()`: Stateless.
- **Process**: `collate_fn(batch: List[Dict]) -> Dict`: Pad and stack.

**Helpers:**
- `StitchingSampler`: Yields indices. If stitching, yield tuple (i, j). Handle odd lengths by dropping last or using single.

**Test Scenarios:**
- **stitching_odd_length**: Dataset size 3. Stitching enabled. (Expect: Yield 1 pair (2 items). Last item might be dropped or yielded alone.)

#### Module: Tokenizer Logic Wrapper
Wraps HuggingFace Tokenizers. Handles persistence and special tokens.

**Related Files:** `src/data/tokenizer.py`

**Lifecycle:**
- **Init**: `__init__(model_name: str)`: Load HF tokenizer.
- **Process**: `encode(text: str) -> List[int]`: Encode text. Handle empty strings gracefully.
- **Updates**:
  - `save_pretrained`: Save tokenizer artifacts (vocab.json, merges.txt) to disk.

**Test Scenarios:**
- **special_tokens**: Encode text with unknown chars. (Expect: Result contains <UNK> token ID.)
- **save_and_load**: Save tokenizer, then load from that path. (Expect: Loaded tokenizer behaves identically.)

#### Module: Welford Scaler Logic
Pure logic for Welford's algorithm. Handles edge cases like zero variance or uninitialized state.

**Related Files:** `src/data/scaler.py`

**Lifecycle:**
- **Init**: `__init__(dim: int)`: Init stats. Set `is_fitted=False`.
- **Process**: `partial_fit(x: Tensor) -> None`: Update stats. Set `is_fitted=True`.
- **Updates**:
  - `transform`: Normalize. If std < epsilon, use 1.0 to avoid div/0. Raise error if not fitted.

**Helpers:**
- `_check_fitted`: Raise RuntimeError if not fitted.

**Test Scenarios:**
- **transform_before_fit**: Call transform immediately after init. (Expect: Raise RuntimeError.)
- **constant_value_handling**: Fit on [5, 5, 5] (Variance=0). Transform [5]. (Expect: Result is 0 (or close), no NaN/Inf.)

#### Module: Throughput Probe Block
A passthrough block that measures items/second.

**Related Files:** `src/data/blocks/probe.py`

**Lifecycle:**
- **Init**: `__init__(config: Dict)`: Init timer.
- **Process**: `process(data: Any) -> Any`: Update count/time. Log if interval passed. Return data unchanged.

**Test Scenarios:**
- **passthrough**: Pass data. (Expect: Data returned identical.)

#### Module: Parameter Schedulers
Learning Rate and Weight Decay schedulers. Supports Warmup phases.

**Related Files:** `src/engine/scheduler.py`

**Lifecycle:**
- **Init**: `__init__()`: Stateless factory.
- **Process**: `get_scheduler(optimizer, config) -> LRScheduler`: Instantiate scheduler. If `warmup_steps > 0` in config, wrap in a WarmupScheduler.

**Test Scenarios:**
- **create_cosine**: Config: type='cosine'. (Expect: Return CosineAnnealingLR.)
- **warmup_logic**: Config: warmup_steps=100. (Expect: Returned scheduler starts at LR=0 and ramps up.)

#### Module: Augmentation Benchmark
Script to compare CPU vs GPU augmentation throughput.

**Related Files:** `scripts/benchmarks/aug_strategy_compare.py`

**Lifecycle:**
- **Init**: `main()`: Run comparison suite.
- **Process**: `measure_strategy(strategy_name: str, batch_size: int, device: str) -> float`: Run dummy loop with specific aug strategy on specific device.

**Test Scenarios:**
- **run_comparison**: Run script. (Expect: Output JSON report comparing CPU vs GPU speeds.)

#### Module: Arrow Source Block
A concrete Data Cell that reads from an Apache Arrow file (Memory Mapped). Supports filtering by 'split' column.

**Related Files:** `src/data/blocks/sources.py`

**Lifecycle:**
- **Init**: `__init__(config: Dict)`: Config: `arrow_path`, `split` (optional, e.g., 'train'). Open Arrow table.
- **Process**: `process(indices: List[int] = None) -> Iterator[Dict]`: Yields rows from the Arrow table. If `split` was configured, only yields rows where column['split'] matches.
- **Updates**:
  - `__len__`: Return count of rows (matching split).

**Helpers:**
- `_filter_indices`: Pre-compute indices that match the requested split.

**Test Scenarios:**
- **read_all**: Read arrow file without split filter. (Expect: Yield all rows.)
- **filter_split**: Arrow has 'split' col with 'train', 'val'. Config split='train'. (Expect: Yield only rows where split=='train'.)
- **memory_mapping**: Open large file. (Expect: RAM usage does not spike (uses mmap).)

#### Module: Data Proteins (Types)
Defines the standard data envelopes (Proteins) used for communication between Cells. Ensures that a Block's output matches the next Block's input.

**Related Files:** `src/core/types.py`

**Lifecycle:**
- **Init**: `__init__()`: Define Dataclasses: Sample, Batch, VideoMetadata.
- **Process**: `validate_sample(data: Any) -> bool`: Check if a dictionary matches the expected Sample schema (keys, types).

**Test Scenarios:**
- **instantiate_sample**: Create a Sample object with valid data. (Expect: Success.)
- **validate_schema_mismatch**: Pass a dict missing required keys to validate_sample. (Expect: Return False or raise TypeError.)
