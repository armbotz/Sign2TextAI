# Execution Roadmap

### Agentic Rules
- **NO PLACEHOLDERS**: Never leave code as `pass` or `# TODO`. If logic is complex, ask the user. If simple, implement it fully.
- **CONFIG FIRST**: Before implementing a class (e.g., `DeepLearningRunner`), define its configuration schema in `src/core/config.py` and `config/defaults.yaml`. The Config is the contract.
- **NO MAGIC NUMBERS**: Do not hardcode default values (e.g., `lr=0.001`) in function signatures. Read them from the Config object. The only allowed defaults are `None`.
- **TEST HIERARCHY**: 1. **Unit Test** (Mocked inputs). 2. **Integration Test** (Real components, Mock data). 3. **Dry Run** (Real components, Real data, 1 batch). Code is not 'Done' until level 3 passes.
- **STRICT DOCS**: Update `docs/api_reference.md` and `docs/architecture.md` immediately after modifying core components. Do not wait for a 'cleanup' phase.
- **ASK ON AMBIGUITY**: If a mathematical operation depends on dataset specifics (e.g., Adjacency Matrix construction), STOP and ask the user for the schema/indices.
- **FILE IMMUTABILITY**: Once a module (e.g., `src/core/registry.py`) is marked 'Complete' in a previous step, do not modify it unless absolutely necessary for a bugfix. Extend, don't rewrite.

### Implementation Steps
#### Step 1: Project Initialization & Governance (TASK)
Setup the repository structure, dependency management, and explicit rules documentation.

**Affected Files:** `pyproject.toml`, `README.md`, `RULES.md`, `.gitignore`, `src/__init__.py`, `tests/__init__.py`
**Validation:**
- Run `pip install -e .` successfully.
- Run `pytest` (should collect 0 tests but pass).

#### Step 2: Core Infrastructure (Config, Registry) (INCREMENT)
Implement the Pydantic Configuration system, Component Registry, and essential System/IO utilities.

**Implemented Modules:** `Configuration Manager`, `Universal Registry`, `IO & Path Manager`, `System Governance`
**Affected Files:** `src/core/config.py`, `src/core/registry.py`, `src/core/io.py`, `src/core/system.py`
**Validation:**
- test_scenarios for mod-core-config
- test_scenarios for mod-core-registry
- test_scenarios for mod-core-io
- test_scenarios for mod-core-sys

#### Step 3: Data Block Interface & Proteins (INCREMENT)
Define the 'Proteins' (Data Types) and the abstract `Block` interface. Implement the first concrete block (`FileSourceBlock`) to prove the concept.

**Implemented Modules:** `Data Proteins (Types)`, `Abstract Block Interface`, `File Source Block`
**Affected Files:** `src/core/types.py`, `src/core/block.py`, `src/data/blocks/sources.py`
**Validation:**
- test_scenarios for mod-core-types
- test_scenarios for mod-core-block
- test_scenarios for mod-data-source

#### Step 4: Data Logic Libraries (Tokenizer, Scaler) (INCREMENT)
Implement the standalone logic for Tokenization and Scaling. These are pure Python classes with no dependency on the Block interface.

**Implemented Modules:** `Tokenizer Logic Wrapper`, `Welford Scaler Logic`
**Affected Files:** `src/data/tokenizer.py`, `src/data/scaler.py`
**Validation:**
- test_scenarios for mod-data-tokenizer-logic
- test_scenarios for mod-data-scaler-logic

#### Step 5: Augmentation Logic (INCREMENT)
Implement Data Augmentation logic early so Adapters can import them.

**Implemented Modules:** `Geometric Augmentation`, `Signal Augmentation`, `Text Augmentation`
**Affected Files:** `src/data/augmentation/geometric.py`, `src/data/augmentation/signal.py`, `src/data/augmentation/text.py`
**Validation:**
- test_scenarios for mod-aug-geo
- test_scenarios for mod-aug-sig
- test_scenarios for mod-aug-text

#### Step 6: Standard Data Blocks & Sources (INCREMENT)
Wrap the logic libraries into 'Cells' (Blocks) and implement the Legacy Source and the new Arrow Source.

**Implemented Modules:** `Arrow Sink Block`, `Tokenizer Block`, `Welford Scaler Block`, `Legacy V3 Source Block`, `Arrow Source Block`
**Affected Files:** `src/data/blocks/sinks.py`, `src/data/blocks/text.py`, `src/data/blocks/normalization.py`, `src/data/blocks/sources.py`
**Validation:**
- test_scenarios for mod-data-sink
- test_scenarios for mod-data-tokenizer
- test_scenarios for mod-data-scaler
- test_scenarios for mod-data-legacy
- test_scenarios for mod-data-source-arrow

#### Step 7: Runtime Adapters (INCREMENT)
Implement the Adapter layer that connects the Source (Arrow) to the Tensors, using the Tokenizer, Scaler, and Augmentation logic.

**Implemented Modules:** `Abstract Data Adapter`, `Runtime Data Adapter`
**Affected Files:** `src/data/adapters/base.py`, `src/data/adapters/runtime.py`
**Validation:**
- test_scenarios for mod-data-adapt-runtime

#### Step 8: Visualization Tools (INCREMENT)
Implement the visual debugging tools. Required for sanity checks in the Loader and Benchmarks.

**Implemented Modules:** `Visual Plotter`, `GIF Maker`
**Affected Files:** `src/visualization/plotter.py`, `src/visualization/gif_maker.py`
**Validation:**
- test_scenarios for mod-vis-plotter
- test_scenarios for mod-vis-gif

#### Step 9: The Runtime Loader (INCREMENT)
Implement the DataLoader Block. With the Adapter and Visualization tools ready, we can verify the full pipeline.

**Implemented Modules:** `Runtime Loader Block`, `DataLoader Logic (Samplers/Collate)`, `Throughput Probe Block`
**Affected Files:** `src/data/blocks/loader.py`, `src/data/loader.py`, `src/data/blocks/probe.py`
**Validation:**
- test_scenarios for mod-data-loader
- test_scenarios for mod-data-loader-logic
- test_scenarios for mod-data-probe

#### Step 10: Dataset Scan Job (INCREMENT)
Implement the Dataset Scan Job to compute stats and vocab.

**Implemented Modules:** `Dataset Scan Job`
**Affected Files:** `src/data/scan.py`
**Validation:**
- test_scenarios for mod-data-scan

#### Step 11: Entry Points & Benchmarks (INCREMENT)
Implement the CLI scripts and hardware benchmarks. Can now run cpu_throughput.py using the Legacy Source.

**Implemented Modules:** `Train Script (CLI)`, `Sweep Script (CLI)`, `CPU Throughput Benchmark`, `Augmentation Benchmark`
**Affected Files:** `scripts/train.py`, `scripts/sweep.py`, `scripts/benchmarks/cpu_throughput.py`, `scripts/benchmarks/aug_strategy_compare.py`
**Validation:**
- test_scenarios for mod-script-train
- test_scenarios for mod-script-sweep
- test_scenarios for mod-bench-cpu
- test_scenarios for mod-bench-aug

#### Step 12: ASL Offline Processing (ETL) (INCREMENT)
Implement the heavy offline processing machinery to convert raw ASL Parquet files into the Arrow format.

**Implemented Modules:** `Abstract Data Processor`, `ASL Offline Processor`, `Data Integrity Validator`, `ASL Metadata Block`, `MediaPipe Pose Block`
**Affected Files:** `src/data/processors/base.py`, `src/data/processors/asl.py`, `src/data/processors/validator.py`, `src/data/blocks/processing.py`
**Validation:**
- test_scenarios for mod-data-proc-asl
- test_scenarios for mod-data-proc-validator
- test_scenarios for mod-data-asl
- test_scenarios for mod-data-mediapipe

#### Step 13: Modeling Engine (INCREMENT)
Implement the Model Builder, Layer Registry, Loss Factory, and Metrics.

**Implemented Modules:** `Model Builder & Dry-Run Engine`, `Layer Library`, `Loss Factory`, `Metric Registry`
**Affected Files:** `src/model/builder.py`, `src/model/layers/blocks.py`, `src/model/losses.py`, `src/model/metrics.py`
**Validation:**
- test_scenarios for mod-model-builder
- test_scenarios for mod-model-layers
- test_scenarios for mod-model-losses
- test_scenarios for mod-model-metrics

#### Step 14: Execution Engine (INCREMENT)
Implement the Deep Learning Runner, Checkpointing, Logging, and Parameter Schedulers.

**Implemented Modules:** `Deep Learning Runner`, `Checkpoint Manager`, `Unified Logger`, `Parameter Schedulers`
**Affected Files:** `src/engine/runners/deep_learning.py`, `src/engine/callbacks.py`, `src/engine/logger.py`, `src/engine/scheduler.py`
**Validation:**
- test_scenarios for mod-exec-runner
- test_scenarios for mod-exec-checkpoint
- test_scenarios for mod-exec-logger
- test_scenarios for mod-engine-scheduler

#### Step 15: Job Scheduler (INCREMENT)
Implement the Job Queue for chaining multiple experiments.

**Implemented Modules:** `Job Scheduler`
**Affected Files:** `src/execution/queue.py`
**Validation:**
- test_scenarios for mod-exec-scheduler

#### Step 16: Inference & Export (INCREMENT)
Implement the Predictor and ONNX Exporter.

**Implemented Modules:** `Inference Predictor`, `Model Exporter`
**Affected Files:** `src/inference/predictor.py`, `src/inference/export.py`
**Validation:**
- test_scenarios for mod-inf-predictor
- test_scenarios for mod-inf-export

#### Step 17: Documentation & Release (TASK)
Finalize documentation and ensure all tests pass.

**Affected Files:** `README.md`, `CONTRIBUTING.md`
**Validation:**
- Review README.md
- Review CONTRIBUTING.md
