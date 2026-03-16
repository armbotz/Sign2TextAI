# Requirements

### Epic: Core Infrastructure & Configuration
The nervous system of the project. Handles configuration parsing, validation, component registration, and the foundational 'Workspace Rules' for development.

#### Story: Strict Pydantic Configuration System (HIGH)
**Status**: undefined
**Acceptance Criteria:**
- Implement a `Config` class using Pydantic models.
- Support loading from YAML and overriding via CLI (OmegaConf integration).
- Validate types strictly (e.g., learning rate must be float > 0).
- Support 'Partial Configs' for fine-tuning overrides.

#### Story: Universal Component Registry (HIGH)
**Status**: undefined
**Acceptance Criteria:**
- Create a `@register` decorator that maps string names to classes.
- Support separate registries for `Models`, `Adapters`, `Optimizers`, and `Schedulers`.
- Ensure registry can auto-discover modules in the `src` folder.

#### Story: Hardware Governance & Optimization (HIGH)
**Status**: undefined
**Acceptance Criteria:**
- Implement `System.set_high_priority()` to prevent Windows OS throttling.
- Implement VRAM Auto-Calibration (Binary search for max safe batch size) before training starts.
- Add explicit `gc.collect()` and `torch.cuda.empty_cache()` hooks between chained Jobs.
- Implement `DataLoader` tuning (persistent workers, prefetch factor) specifically for the 12-core CPU constraint.

#### Story: Experiment Ledger & Run Versioning (MEDIUM)
**Status**: undefined
**Acceptance Criteria:**
- Implement a strictly versioned output directory structure: `runs/{date}/{job_name}_{hash}/`.
- Create a `run_manifest.json` at the start of every job containing: Git commit hash, full resolved config, and hardware specs.
- Enforce Agent Rule: 'Never delete or overwrite an existing run folder. Always create a new one.'

#### Story: Windows Multiprocessing Guardrails (HIGH)
**Status**: undefined
**Acceptance Criteria:**
- Implement a `WorkerInit` function that sets random seeds correctly for spawned processes (Windows default).
- Add a strict `if __name__ == '__main__':` entry point guard to all execution scripts.
- Configure DataLoader with `persistent_workers=True` and specific prefetch factors optimized for Windows I/O.

#### Story: Abstract Logger Backend (MEDIUM)
**Status**: undefined
**Acceptance Criteria:**
- Define `AbstractLogger` with methods `log_metrics(dict, step)` and `log_hyperparams(dict)`.
- Implement `ConsoleLogger` (Rich text tables) for CLI feedback.
- Implement `TensorBoardLogger` (or WandB) for visual curves.
- Ensure the Runner logs to *all* active loggers defined in the config.

### Epic: Modular Data Engine (The 'Cellular' Pipeline)
A composable engine where data processing is defined by a chain of generic Blocks in the config, not hardcoded Python scripts. Supports 'Hot-Swapping' between new data processing and legacy V3 artifacts.

#### Story: Text Processing & Normalization Blocks (HIGH)
**Status**: undefined
**Acceptance Criteria:**
- Implement `SmolLMTokenizerBlock` in `src/data/blocks/text.py`.
-   - Interface: Wraps HuggingFace Tokenizer.
-   - Process: Input `str` -> Output `List[int]` (Token IDs).
-   - State: `get_state()` returns the trained vocab/config.
- Implement `WelfordScalerBlock` in `src/data/blocks/normalization.py`.
-   - Interface: Online Welford's Algorithm.
-   - Process: Input `Tensor` -> Output `Tensor` (Normalized).
-   - State: `get_state()` returns `mean` and `std` tensors.
- Ensure both blocks can be instantiated via Config and chained in a `PipelineBlock`.

#### Story: Offline Data Integrity Validator (HIGH)
**Status**: undefined
**Acceptance Criteria:**
- Implement a `Validator` class that runs immediately after the Offline Processor.
- Check: No NaNs, Min/Max values are within expected range (e.g., -1 to 1 for coords), and Shapes match the Manifest.
- Blocker: The pipeline must refuse to proceed to training if Validation fails.

#### Story: Visual Debugger for Data Adapters (LOW)
**Status**: undefined
**Acceptance Criteria:**
- Implement `adapter.visualize_batch(batch)` that generates a GIF or plot of the keypoints.
- Automatically save `sanity_check_batch.gif` to the experiment folder at the start of a run.
- **Stitching Support**: If the sample is 'Stitched', the title must show the concatenated text (e.g., 'CAT + RUN').
- **Stitching Support**: Draw vertical red lines on the plot indicating where the stitch points occurred based on metadata.

#### Story: Virtual Indexing & Composite Samplers (HIGH)
**Status**: undefined
**Acceptance Criteria:**
- Implement `AbstractSampler` that yields indices (or metadata objects) to the DataLoader.
- Implement `StitchingSampler`: Logic to randomly select multiple source indices (e.g., `[id_word1, id_word2]`) and yield this as a single 'virtual sample'.
- Ensure the Runtime Adapter can accept a list of indices (composite sample) and stitch the tensors on the fly.
- Support 'Weighted Sampling' to balance rare classes during training.

#### Story: Dataset Scan Job (Stats & Vocab) (HIGH)
**Status**: undefined
**Acceptance Criteria:**
- Implement a standalone `ScanJob` that runs before the heavy Processor.
- Compute global Mean/Std for keypoints using Welford's online algorithm (RAM efficient).
- Train the Tokenizer on the text corpus if a pre-trained one isn't provided.
- Save `stats.json` and `vocab.json` to the global dataset source folder (not the experiment folder) for reuse.

#### Story: The Universal Block Interface (Core) (HIGH)
**Status**: undefined
**Acceptance Criteria:**
- Define the abstract `Block` class in `src/core/block.py`.
- Interface: `configure(config: dict)` (Pydantic validation).
- Interface: `process(input: Any) -> Any` (Pure data transformation).
- Interface: `get_state() / load_state()` (For saving artifacts like vocab/stats).
- Implement `PipelineBlock`: A special Block that holds a list of Blocks and passes data sequentially.

#### Story: Standard Library - Source & Sink Blocks (HIGH)
**Status**: undefined
**Acceptance Criteria:**
- Implement `FileSourceBlock`: Config `path`, `glob_pattern`. Yields `FileProtein` (path, metadata).
- Implement `ArrowSinkBlock`: Config `output_path`, `chunk_size`. Accumulates input Proteins and writes to an Apache Arrow table on disk (Memory Mapped).

#### Story: The 'Legacy' Adapter (V3 Migration) (HIGH)
**Status**: undefined
**Acceptance Criteria:**
- Implement `LegacyV3AdapterBlock`.
- Config: `arrow_path` (Points to existing 17GB file).
- Process: Reads old V3 Arrow schema (Flattened) and converts to V4 `Tensor Proteins` (Time, Nodes, 3) on the fly.
- Goal: Allow V4 to train immediately using V3 data.

#### Story: ASL-Specific Logic (The 'Niche' Cells) (MEDIUM)
**Status**: undefined
**Acceptance Criteria:**
- Implement `ASLMetadataBlock`: Reads ASL Citizen CSVs (train/test) and merges into `VideoMetadata` proteins.
- Implement `MediaPipePoseBlock`: Inputs video path, outputs `Keypoints` tensor (86 points).
- Note: Only needed for processing *new* raw data.

#### Story: The Runtime Loader (Cell-Based) (HIGH)
**Status**: undefined
**Acceptance Criteria:**
- Implement `RuntimeLoaderBlock`.
- Config: `batch_size`, `num_workers`.
- Input: A `SourceBlock` (either Legacy or New Arrow).
- Process: Wraps the source in a `TorchDataLoader` and yields Batches.
- Constraint: Must support 'Hot-Swapping' the source via config.

#### Story: Benchmark & Validation Cells (MEDIUM)
**Status**: undefined
**Acceptance Criteria:**
- Implement `ThroughputProbeBlock`.
- Function: A passthrough block that measures `items/second` and logs it.
- Usage: Can be inserted anywhere in the pipeline config to find bottlenecks.

### Epic: Modular Modeling Engine
The 'Lego Kit' for building models. Supports Dry-Runs, Auto-Dimensioning, and Head Surgery.

#### Story: Dry-Run Builder & Auto-Dimensioning (HIGH)
**Status**: undefined
**Acceptance Criteria:**
- Implement a Builder that accepts a list of layer configs.
- Pass a dummy tensor (CPU) through layers during construction to determine input/output shapes.
- Allow `input_dim: auto` in config, resolved by the previous layer's output.

#### Story: Model Surgery (Head Chopping) (MEDIUM)
**Status**: undefined
**Acceptance Criteria:**
- Implement logic to load a checkpoint but exclude specific layers (e.g., 'final_projection').
- Allow config to specify `load_weights_from: path` and `exclude_layers: [names]`.
- Support freezing specific layers (e.g., `freeze_encoder: true`).

#### Story: Universal Meta-Architecture (The Lego Board) (HIGH)
**Status**: undefined
**Acceptance Criteria:**
- Implement `SequentialMetaModel` for simple layer stacking.
- Implement `GraphMetaModel` to support DAG topologies (Branching/Merging) via config.
- Define a strict `forward` contract: All blocks must accept and return a `dict[str, Tensor]`.
- Ensure the Meta-Model integrates with the Registry to instantiate layers by string name.

#### Story: Checkpoint Introspection & Smart Loading (HIGH)
**Status**: undefined
**Acceptance Criteria:**
- Save a `model_manifest.json` alongside `model.pt` containing layer names, tensor shapes, and the build config.
- Implement `SmartLoader` that compares the current model config vs. the checkpoint manifest.
- Warn about shape mismatches before crashing, providing a clear diff of the conflict.

#### Story: Universal Metric Registry & Contracts (MEDIUM)
**Status**: undefined
**Acceptance Criteria:**
- Create a `@register_metric` decorator.
- Implement a standard interface: `update(preds, targets)` and `compute()`.
- **Contract**: Explicitly define input formats (e.g., Logits vs Probabilities) to ensure compatibility.
- Config integration: The config must accept `metrics: ['accuracy', 'bleu']`, and the Runner instantiates them automatically.

#### Story: Loss Function Registry & Factory (HIGH)
**Status**: undefined
**Acceptance Criteria:**
- Create a `@register_loss` decorator and Registry.
- Implement a factory that instantiates loss functions from config (e.g., `type: CrossEntropy`).
- Support 'Composite Losses': Allow config to specify multiple losses with weights (e.g., `loss: {reconstruction: 1.0, contrastive: 0.5}`).
- Ensure the Loss module handles its own forward pass arguments (decoupling it from the generic Runner).

### Epic: Execution Engine & Job Scheduling
Manages the lifecycle of training runs, sweeps, and multi-stage jobs.

#### Story: Job Scheduler & Chaining (HIGH)
**Status**: undefined
**Acceptance Criteria:**
- Implement a `JobScheduler` that can execute a list of Configs sequentially.
- Support dependencies (e.g., Job B uses the output checkpoint of Job A).
- Handle `KeyboardInterrupt` to pause/skip/cancel the queue.

#### Story: Abstract Runner & Robust Training Loop (HIGH)
**Status**: undefined
**Acceptance Criteria:**
- Define `AbstractRunner` with `setup`, `run`, `teardown` methods.
- Implement `DeepLearningRunner` for PyTorch training loops.
- **Robustness**: Ensure the pipeline runs successfully even if `metrics` or `augmentation` sections are missing in the config.
- **Abstraction**: The training loop must delegate non-essential logic (logging, metrics) to helper classes, keeping the loop clean.
- Include OOM (Out of Memory) recovery logic (clear cache, reduce batch size, restart step).

#### Story: Job Chaining & Artifact Passing (HIGH)
**Status**: undefined
**Acceptance Criteria:**
- Implement a `JobQueue` that accepts a list of Job Configs.
- Support a `dependency` field: `job_b.load_weights = job_a.best_checkpoint`.
- Implement logic to resolve these dynamic paths at runtime (after Job A finishes).
- Allow different Data Adapters per job (e.g., Job 1: PretrainAdapter, Job 2: FinetuneAdapter).

#### Story: Advanced Checkpointing & Auto-Resume (HIGH)
**Status**: undefined
**Acceptance Criteria:**
- Implement `CheckpointManager` that saves `last.ckpt` (end of epoch) and `interrupted.ckpt` (on KeyboardInterrupt/Error).
- Support tracking multiple 'Best' metrics simultaneously (e.g., `best_val_loss.ckpt`, `best_bleu.ckpt`) based on Config.
- Persist 'Metric State' (e.g., current best score) inside the checkpoint so resuming doesn't reset the 'Best' tracker.
- Implement Auto-Resume: If `last.ckpt` exists and config `resume=True`, load it and skip initialization.

#### Story: Advanced Training Optimizations (AMP, Accumulation) (HIGH)
**Status**: undefined
**Acceptance Criteria:**
- Implement Automatic Mixed Precision (AMP) support, enabled by default in config.
- Implement `GradScaler` logic to prevent underflow during FP16 training.
- Implement Gradient Accumulation: Accumulate gradients over N steps before `optimizer.step()`.
- Support Gradient Checkpointing (activation checkpointing) via config to save VRAM.

### Epic: UI & Visualization Support
Preparing the backend to support a future React-based visual builder.

#### Story: Config Export & Status API (LOW)
**Status**: undefined
**Acceptance Criteria:**
- Ensure all Pydantic configs can be exported to JSON Schema (for UI form generation).
- Implement a simple file-watcher or socket that writes 'current_status.json' for a UI to read.
- Ensure logs are structured (JSON lines) for easy parsing by external tools.

### Epic: Agentic Workflow & Governance
Rules, TDD strategies, and validation steps to ensure the AI coder stays on track and maintains code quality.

#### Story: Strict TDD & Workspace Rules (HIGH)
**Status**: undefined
**Acceptance Criteria:**
- Define a `CONTRIBUTING.md` or `RULES.md` that explicitly forbids modifying code without a failing test.
- Establish a 'Plan -> Test -> Code -> Refactor' loop requirement.
- Define strict module boundaries (e.g., 'Data code never imports Model code').

#### Story: The 'Mock First' Development Protocol (HIGH)
**Status**: undefined
**Acceptance Criteria:**
- Rule: Before writing the real DataProcessor, the agent MUST write a `MockDataProcessor` that generates synthetic random data in the correct shape.
- Rule: The entire training loop must run on the Mock Data for 1 epoch (Dry Run) to prove the shapes align.
- Only after the Mock Dry Run passes is the agent allowed to implement the real file reader.

### Additional Stories
#### Story: Hardware Bottleneck Benchmarking Suite (MEDIUM)
**Acceptance Criteria:**
- Implement `scripts/benchmarks/cpu_throughput.py`: Runs the full Data Pipeline (Loader -> Adapter -> Augment -> Collate) in a tight loop *without* a model to measure max batches/second.
- Implement `scripts/benchmarks/aug_strategy_compare.py`: Runs a dummy training loop comparing 'CPU Augmentation' vs 'GPU Augmentation' (e.g., Kornia) to determine the optimal strategy for the specific hardware.
- Output a JSON report recommending `num_workers` and `prefetch_factor` based on the throughput results.
