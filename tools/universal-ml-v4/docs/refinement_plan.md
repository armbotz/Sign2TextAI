# Refinement & ASL Training Plan

This plan addresses the critiques in `docs/verification_report.md` and outlines the steps to achieve a functional ASL training pipeline.

## Phase 1: Fixing Stubs & Infrastructure (Addressing Verification Report) - COMPLETED

### 1.1 Command Line Interfaces
- [x] **`scripts/train.py`**: Wired up `DeepLearningRunner` and enabled auto-discovery.
- [x] **`scripts/sweep.py`**: Replaced stub with real `JobScheduler` and implemented completed job filtering.
- [x] **`scripts/benchmarks/cpu_throughput.py`**: Implemented `main()` entry point.
- [x] **`scripts/benchmarks/aug_strategy_compare.py`**: Implemented `main()` entry point with CPU/GPU comparison.

### 1.2 Core Logic Enhancements
- [x] **`src/data/processors/validator.py`**: Enhanced `validate()` with `NaN` checks for floats and tensors.
- [x] **`src/engine/runners/deep_learning.py`**: Added `interrupted.ckpt` saving and `.finished` marker generation.
- [x] **`src/model/losses.py`**: Fixed bare `except:` to `except Exception:`.
- [x] **`tests/scripts`**: Fixed `PYTHONPATH` issues in subprocess tests.

## Phase 2: ASL Specialization (Word-Level Classifier) - NEXT

### 2.1 Metrics & Vocabulary
- [ ] **`src/model/metrics.py`**: Implement `TopKAccuracy` metric.
- [ ] **Gloss Vocabulary**: Create a "Gloss Tokenizer" (Simple Word-to-ID mapping) for ASL Citizen classification.

### 2.2 Visualization
- [ ] **Skeleton Connections**: Define the 86-point MediaPipe connection list based on `docs/data/data_documentation.md`.

### 2.3 MLP Test Run
- [ ] **`config/asl_mlp_test.yaml`**: Create a configuration for a simple MLP classifier using the real paths from documentation.

## Phase 3: Pre-training & Fine-tuning (Seq2Seq) - HOLD

### 3.1 Model Suggestion
- **Proposed Architecture**: ST-GCN + Transformer Decoder.
- **Pre-training Job**: Word-level classification on ASL Citizen.
- **Fine-tuning Job**: Sentence-level Seq2Seq translation on How2Sign.

### 3.2 Seq2Seq Implementation
- [ ] **`src/engine/runners/deep_learning.py`**: Enhance for translation tasks.
- [ ] **`src/inference/predictor.py`**: Implement sequence decoding logic.

## Information Provided in `data_documentation.md` (Checked)
- [x] **86-point MediaPipe Index Mapping**: Detailed ranges provided (Pose 0-32, Face 33-500, etc.)
- [x] **Data Paths**: Real paths for How2Sign and ASL Citizen parquets established.
- [ ] **86-point Adjacency Matrix**: Need to derive the connections for the 86 selected indices specifically.

## Timeline
1. **Current**: Phase 1 finished and verified.
2. **Next Action**: Implement Phase 2 (Metrics, Vocab, MLP Config).
