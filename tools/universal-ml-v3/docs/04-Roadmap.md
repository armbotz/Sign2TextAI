# Execution Roadmap

### Agentic Rules
- **NO PLACEHOLDERS**: Never leave code as `pass` or `# TODO`. If logic is complex, ask the user. If simple, implement it fully.
- **CONFIG FIRST**: Before implementing a class (e.g., `DeepLearningRunner`), define its configuration schema in `src/core/config.py` and `config/defaults.yaml`. The Config is the contract.
- **NO MAGIC NUMBERS**: Do not hardcode default values (e.g., `lr=0.001`) in function signatures. Read them from the Config object. The only allowed defaults are `None`.
- **TEST HIERARCHY**: 1. **Unit Test** (Mocked inputs). 2. **Integration Test** (Real components, Mock data). 3. **Dry Run** (Real components, Real data, 1 batch). Code is not 'Done' until level 3 passes.
- **STRICT DOCS**: Update `docs/api_reference.md` and `docs/architecture.md` immediately after modifying core components. Do not wait for a 'cleanup' phase.
- **PLAN BEFORE CODE**: Before modifying any `.py` file for a new feature, update the Implementation Plan/Docs to reflect the change. Request user confirmation if the scope > 1 file.
- **ASK ON AMBIGUITY**: If a mathematical operation depends on dataset specifics (e.g., Adjacency Matrix construction), STOP and ask the user for the schema/indices.
- **FILE IMMUTABILITY**: Once a module (e.g., `src/core/registry.py`) is marked 'Complete' in a previous step, do not modify it unless absolutely necessary for a bugfix. Extend, don't rewrite.

### Implementation Steps
#### Step 1: Project Initialization & Governance (TASK)
Setup the repository structure, dependency management, and explicit rules documentation.

**Affected Files:** `pyproject.toml`, `README.md`, `RULES.md`, `.gitignore`, `src/__init__.py`, `tests/__init__.py`
**Validation:**
- Run `pip install -e .` successfully.
- Run `pytest` (should collect 0 tests but pass).

#### Step 2: Core Infrastructure (Config & Registry) (INCREMENT)
Build the nervous system. The Registry allows us to decouple string names in YAML from Python classes. The Config system ensures type safety.

**Affected Files:** `src/core/config.py`, `src/core/registry.py`, `src/core/io.py`, `src/core/system.py`, `config/defaults.yaml`, `tests/core/test_config.py`, `tests/core/test_registry.py`
**Validation:**
- Unit Test: Register a dummy class and retrieve it via string name.
- Unit Test: Load `defaults.yaml`, override a value via CLI args, and validate types.

#### Step 3: Data Phase 1: Offline Processing (Raw -> Arrow) (INCREMENT)
Implement the heavy lifting. We must be able to convert raw Parquet shards into our optimized Arrow cache, validate its integrity, and generate global statistics.

**Affected Files:** `src/data/processors/base.py`, `src/data/processors/asl.py`, `src/data/processors/validator.py`, `src/data/scan.py`, `src/data/tokenizer.py`, `src/data/scaler.py`, `tests/data/test_processors.py`, `tests/data/test_scan.py`
**Validation:**
- Integration Test: Run `ASLProcessor` on the `ghost-data/raw` example. Verify `dataset.arrow` and `manifest.json` are created.
- **CRITICAL**: Run `Validator` on the generated arrow file. Assert NO NaNs exist and shapes match the manifest.
- Integration Test: Run `ScanJob`. Verify `stats.json` and `vocab.json` are created.

#### Step 4: Data Phase 2: Runtime Loading (Arrow -> Tensor) (INCREMENT)
Implement the high-speed loader and visual debugging tools. We validate performance and visual correctness here before moving to modeling.

**Affected Files:** `src/data/adapters/base.py`, `src/data/adapters/runtime.py`, `src/data/loader.py`, `src/data/augmentation/geometric.py`, `src/data/augmentation/signal.py`, `src/data/augmentation/text.py`, `src/visualization/plotter.py`, `scripts/benchmarks/cpu_throughput.py`, `scripts/benchmarks/aug_strategy_compare.py`, `tests/data/test_adapter.py`, `tests/data/test_loader.py`
**Validation:**
- Unit Test: `RuntimeAdapter` correctly slices the Arrow file and applies the Scaler.
- **VISUAL CHECK**: Generate `sanity_check.gif` from the Adapter output. Verify keypoints look human and augmentations (rotation/masking) are applied correctly.
- **CRITICAL**: Run `scripts/benchmarks/cpu_throughput.py`. It must sustain > 5 batches/sec on the CPU.
- **BENCHMARK**: Run `scripts/benchmarks/aug_strategy_compare.py` to decide on CPU vs GPU augmentation.

#### Step 5: The Walking Skeleton (Engine Integration) (INCREMENT)
Connect the Data Pipeline to the Training Loop. We use a trivial model (Linear) and a basic Task (Supervised) to test the plumbing. This is the 'Hello World' of the full system.

**Affected Files:** `src/engine/runners/base.py`, `src/engine/runners/deep_learning.py`, `src/engine/tasks/base.py`, `src/engine/tasks/supervised.py`, `src/modeling/layers/atomic.py`, `src/modeling/meta_arch.py`, `scripts/train.py`, `tests/engine/test_runner.py`
**Validation:**
- Integration Test: Run `train.py` with `debug: true`. It should load the Real Data, initialize a simple Linear Model, run 1 Forward/Backward pass via the `SupervisedTask`, and exit successfully.
- Verify no OOM errors and correct loss calculation.

#### Step 6: Robust Engine Features (Logs, Checkpoints, Schedulers) (INCREMENT)
Flesh out the Runner. Add the essential features for long-running jobs: Persistence, Observability, and Optimization.

**Affected Files:** `src/engine/logger.py`, `src/engine/checkpointer.py`, `src/engine/callbacks.py`, `src/engine/scheduler.py`, `src/modeling/losses.py`, `src/modeling/metrics.py`, `tests/engine/test_checkpointer.py`
**Validation:**
- Integration Test: Run training, interrupt with Ctrl+C, resume. Verify it loads from `interrupted.ckpt`.
- Verify Tensorboard logs are written.
- Verify Learning Rate decays according to schedule.

#### Step 7: The Lego Kit (Advanced Modeling) (INCREMENT)
Implement the complex neural network components and the Dry-Run Builder logic.

**Affected Files:** `src/modeling/builder.py`, `src/modeling/layers/common.py`, `src/modeling/layers/blocks.py`, `tests/modeling/test_builder.py`, `tests/modeling/test_blocks.py`
**Validation:**
- Unit Test: `Builder` correctly infers `input_dim: auto` using a dry run.
- Unit Test: Complex blocks (STGCN, Transformer) forward pass preserves expected shapes.

#### Step 8: Orchestration & Sweeps (INCREMENT)
Implement the Job Queue and Sweep logic to manage multiple experiments.

**Affected Files:** `src/execution/queue.py`, `scripts/sweep.py`, `tests/execution/test_queue.py`
**Validation:**
- Integration Test: Define a sweep with 2 configs. Run `sweep.py`. Verify both jobs execute sequentially.

#### Step 9: Inference, Visualization & Polish (INCREMENT)
Finalize the user-facing tools for using the trained models.

**Affected Files:** `src/inference/predictor.py`, `src/inference/export.py`, `src/visualization/plotter.py`, `src/visualization/gif_maker.py`, `tests/inference/test_predictor.py`, `tests/inference/test_export.py`
**Validation:**
- End-to-End: Train a model, export it to ONNX using `export.py`.
- Load the exported model in `Predictor`, run inference on a sample, and generate a GIF.
