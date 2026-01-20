# Project Structure
```text
📁 universal-ml-v3  // Project Root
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
    📁 modeling  // Modeling Engine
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
      📁 tasks  // Task Objectives (Batch -> Loss)
        📄 base.py  // AbstractTask interface
        📄 supervised.py  // Standard Supervised Learning Task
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
    📁 modeling  // Tests for Modeling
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

# Module: Core Infrastructure
The nervous system. Contains the `Config` parser (Pydantic/OmegaConf) for strict validation, the `Registry` for decoupling class names from implementation, `IOManager` for path handling, and `System` utilities for Windows priority/GC.

**Related Files:** src/core/config.py, src/core/registry.py, src/core/io.py, src/core/system.py



---

# Module: Data Processing (Offline)
The 'Data Firewall'. Contains `Processors` to convert Raw Parquet -> Arrow (MMAP), the `Validator` to enforce data integrity (NaN checks), and the `ScanJob` to compute global Welford statistics and train the Tokenizer.

**Related Files:** src/data/processors/base.py, src/data/processors/asl.py, src/data/processors/validator.py, src/data/scan.py



---

# Module: Data Runtime (Online)
The high-speed feed. Contains `Adapters` (Arrow -> Tensor), `HybridBucketSampler` for dynamic batching, `Tokenizer` (Rust wrapper), `Scaler` (Streaming), and `Augmentation` modules (Geometric, Signal, Text).

**Related Files:** src/data/adapters/base.py, src/data/adapters/runtime.py, src/data/loader.py, src/data/tokenizer.py, src/data/scaler.py, src/data/augmentation/geometric.py, src/data/augmentation/signal.py, src/data/augmentation/text.py



---

# Module: Modeling Engine
The 'Lego Kit'. Contains the `Builder` with Dry-Run/Auto-Dim logic, `MetaArchitectures` (Sequential/Graph), `Layers` (Atomic, Blocks like STGCN/Transformer), `LossRegistry` (Composite Losses), and `MetricRegistry`.

**Related Files:** src/modeling/builder.py, src/modeling/layers/common.py, src/modeling/layers/blocks.py, src/modeling/losses.py, src/modeling/metrics.py



---

# Module: Training Engine
The execution logic. Contains the `DeepLearningRunner` (Loop, AMP, Accumulation), `Task` abstraction (Objective decoupling), `Logger` (Tensorboard), `Checkpointer` (Auto-resume), and `Scheduler` (LR/Param decay).

**Related Files:** src/engine/runners/base.py, src/engine/runners/deep_learning.py, src/engine/tasks/base.py, src/engine/tasks/supervised.py, src/engine/callbacks.py, src/engine/logger.py, src/engine/scheduler.py



---

# Module: Execution & Orchestration
The job manager. Contains `JobQueue` for dependency chaining, `Sweep` for hyperparam search, and `Benchmarks` (`cpu_throughput`, `aug_strategy`) to validate hardware limits.

**Related Files:** src/execution/queue.py, scripts/sweep.py, scripts/train.py, scripts/benchmarks/cpu_throughput.py, scripts/benchmarks/aug_strategy_compare.py



---

# Module: Inference & Visualization
Post-training tools. Contains `Predictor` for standalone inference, `Export` for ONNX conversion, `Plotter` for skeleton rendering, and `GifMaker` for visual debugging.

**Related Files:** src/inference/predictor.py, src/inference/export.py, src/visualization/plotter.py, src/visualization/gif_maker.py

