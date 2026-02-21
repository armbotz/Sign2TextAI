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

## Phase 2: ASL Specialization (Word-Level Classifier) - COMPLETED

### 2.1 Metrics & Vocabulary
- [x] **`src/model/metrics.py`**: Implemented `TopKAccuracy` metric.
- [x] **Gloss Vocabulary**: Created `GlossTokenizer` (Simple Word-to-ID mapping) in `src/data/tokenizer.py`.

### 2.2 Visualization
- [x] **Skeleton Connections**: Defined 86-point MediaPipe connections in `config/connections.yaml`.

### 2.3 MLP Test Run
- [x] **`config/asl_mlp_test.yaml`**: Created a configuration for a simple MLP classifier using real paths.
- [x] **Optimization Verify**: Added `test_batch_overfit` to verify the runner can actually train models.

## Phase 3: Pre-training & Fine-tuning (Seq2Seq) - NEXT

### 3.1 Model Suggestion
- **Proposed Architecture**: ST-GCN + Transformer Decoder.
- **Pre-training Job**: Word-level classification on ASL Citizen.
- **Fine-tuning Job**: Sentence-level Seq2Seq translation on How2Sign.

### 3.2 Seq2Seq Implementation
- [ ] **`src/engine/runners/deep_learning.py`**: Enhance for translation tasks.
- [ ] **`src/inference/predictor.py`**: Implement sequence decoding logic.

## Timeline
1. **Current**: Phase 1 & 2 finished and verified.
2. **Next Action**: User to run MLP test or proceed to Phase 3.
