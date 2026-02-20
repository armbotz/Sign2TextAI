# Refinement & ASL Training Plan

This plan addresses the critiques in `docs/verification_report.md` and outlines the steps to achieve a functional ASL training pipeline.

## Phase 1: Fixing Stubs & Infrastructure (Addressing Verification Report)

### 1.1 Command Line Interfaces
- [ ] **`scripts/train.py`**: Uncomment `DeepLearningRunner` instantiation and wire up data loaders via the Registry.
- [ ] **`scripts/sweep.py`**: Replace `JobSchedulerStub` with the real `JobScheduler` from `src/execution/queue.py`.
- [ ] **`scripts/sweep.py`**: Implement `_filter_completed_jobs` using a `.finished` marker file in the run directory.
- [ ] **`scripts/benchmarks/cpu_throughput.py`**: Implement the `main()` function to run the benchmark from CLI.
- [ ] **`scripts/benchmarks/aug_strategy_compare.py`**: Implement the `main()` function to compare CPU vs. GPU throughput.

### 1.2 Core Logic Enhancements
- [ ] **`src/data/processors/validator.py`**: Update `validate()` to check for `NaN` values using `torch.isnan()` or `math.isnan()`.
- [ ] **`src/engine/runners/deep_learning.py`**: Add `interrupted.ckpt` saving on `KeyboardInterrupt`.
- [ ] **`src/model/losses.py`**: Fix bare `except:` to `except Exception:`.
- [ ] **`tests/scripts`**: Fix `PYTHONPATH` issues in subprocess tests.

## Phase 2: ASL Specialization (Word-Level Classifier)

### 2.1 Metrics & Vocabulary
- [ ] **`src/model/metrics.py`**: Implement `TopKAccuracy` metric.
- [ ] **Gloss Vocabulary**: Create a "Gloss Tokenizer" (Simple Word-to-ID mapping) for ASL Citizen classification.

### 2.2 Visualization
- [ ] **Skeleton Connections**: Define the 86-point MediaPipe connection list in `config/defaults.yaml` for `PosePlotter`.

### 2.3 MLP Test Run
- [ ] **`config/asl_mlp_test.yaml`**: Create a configuration for a simple MLP classifier:
    - Input: Flattened keypoints (Nodes * Channels).
    - Model: Sequential(Linear -> ReLU -> BatchNorm -> Dropout -> Linear).
    - Data: Point to ASL Citizen `.arrow` files from v3.

## Phase 3: Pre-training & Fine-tuning (Seq2Seq)

### 3.1 Model Suggestion
- **Proposed Architecture**: **Transformer Encoder-Decoder** or **Spatio-Temporal GCN (ST-GCN) + Transformer Decoder**.
    - *Why?* ST-GCN excels at extracting local spatial features from skeletons, while the Transformer Decoder handles the sequence generation for How2Sign sentences.
- **Pre-training Job**: Word-level classification on ASL Citizen (Train + Test merged).
- **Fine-tuning Job**: Sentence-level Seq2Seq translation on How2Sign.

### 3.2 Seq2Seq Implementation
- [ ] **`src/engine/runners/deep_learning.py`**: Enhance `_run_batch` to support decoding loops (Greedy/Beam Search) for translation tasks.
- [ ] **`src/inference/predictor.py`**: Implement sequence decoding logic.

## Information Needed from User

| Item | Status |
|---|---|
| **86-point MediaPipe Index Mapping** | Need: Pose range, Face range, Left Hand range, Right Hand range. |
| **86-point Adjacency Matrix/Connections** | Need: List of (start, end) indices for drawing lines. |
| **How2Sign Data Paths** | Need: Path to MediaPipe keypoints for How2Sign dataset. |
| **ASL Citizen Schema** | Inferring from v3: `keypoints`, `text`, `split`. |

## Timeline
1. **Immediate**: Complete Phase 1 (Infrastructure fixes).
2. **Next**: Configure and run the **Simple MLP Test** on ASL Citizen data.
3. **Future**: Implement Seq2Seq support and begin Pre-training.
