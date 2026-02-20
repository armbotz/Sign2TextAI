# Deep Verification Report: Steps 8–17

## Test Suite Summary
```
101 passed, 4 failed, 1 skipped
```
The **4 failures** are all in `tests/scripts/test_train.py` and `tests/scripts/test_sweep.py` — CLI subprocess tests that fail because `PYTHONPATH` isn't set in the subprocess environment. **All module logic tests pass.**

---

## 🔴 Mock / Placeholder Code Found

These are implementations that are **not real** — they exist as stubs or structural placeholders.

| File | Issue | Severity |
|---|---|---|
| [train.py#L54-60](file:///g:/PythonProjects/_for_classes/Sign2TextAI/tools/universal-ml-v4/scripts/train.py#L54-L60) | Runner instantiation is **commented out** with a `logger.info("Runner would start here")` stub. | 🔴 **HIGH** — Script can't actually train. |
| [sweep.py#L12-19](file:///g:/PythonProjects/_for_classes/Sign2TextAI/tools/universal-ml-v4/scripts/sweep.py#L12-L19) | Uses `JobSchedulerStub` — a dummy class that just logs job names. The real `JobScheduler` in `queue.py` exists but isn't wired in. | 🔴 **HIGH** — `sweep.py` doesn't actually orchestrate. |
| [sweep.py#L32-34](file:///g:/PythonProjects/_for_classes/Sign2TextAI/tools/universal-ml-v4/scripts/sweep.py#L32-L34) | `_filter_completed_jobs` returns jobs unchanged — no skip logic. | 🟡 MEDIUM |
| [cpu_throughput.py#L53-57](file:///g:/PythonProjects/_for_classes/Sign2TextAI/tools/universal-ml-v4/scripts/benchmarks/cpu_throughput.py#L53-L57) | `main()` just logs a message. The `measure()` function is real but isn't called. | 🟡 MEDIUM |
| [aug_strategy_compare.py#L30-36](file:///g:/PythonProjects/_for_classes/Sign2TextAI/tools/universal-ml-v4/scripts/benchmarks/aug_strategy_compare.py#L30-L36) | `main()` just logs a message. The `measure_strategy()` function is real but isn't called. | 🟡 MEDIUM |

---

## 🟡 Generic Code Needing ASL-Specific Specialization

These modules are **real implementations** but currently use generic/placeholder values. You'll need to customize them for ASL → English word-level training.

### 1. Model Architecture — `STGCNBlock` is a Placeholder
[blocks.py](file:///g:/PythonProjects/_for_classes/Sign2TextAI/tools/universal-ml-v4/src/model/layers/blocks.py)
- `STGCNBlock` has **no graph convolution** — it's a temporal `Conv2d` only. No adjacency matrix, no graph reasoning.
- For ASL, you need a real ST-GCN (or similar) with the **86-point MediaPipe skeleton adjacency matrix**.
- `LinearBlock` is real and functional.

### 2. Metrics — Only `Accuracy` Registered
[metrics.py](file:///g:/PythonProjects/_for_classes/Sign2TextAI/tools/universal-ml-v4/src/model/metrics.py)
- Only `Accuracy` exists. For ASL word-level classification you'll likely want:
  - **Top-K Accuracy** (Top-5 for large vocab)
  - **Per-class Precision/Recall** (to catch rare signs)
  - Possibly **Confusion Matrix** logging

### 3. Loss — Hardcoded Options
[losses.py](file:///g:/PythonProjects/_for_classes/Sign2TextAI/tools/universal-ml-v4/src/model/losses.py)
- `LossFactory` supports `CrossEntropy`, `MSE`, `LabelSmoothing`, and registry-based custom losses.
- For ASL word-level classification, `CrossEntropy` or `LabelSmoothing` works fine ✅
- Bare `except:` on line 58 should be `except Exception:` (code quality)

### 4. Runner — Classification-Only Forward Pass
[deep_learning.py](file:///g:/PythonProjects/_for_classes/Sign2TextAI/tools/universal-ml-v4/src/engine/runners/deep_learning.py)
- `_run_batch` uses `targets = batch["tokens"]` as classification labels and does **global average pooling** to reduce `(B, T, V, C)` → `(B, C)`.
- This works for **word-level classification** (single gloss per video) ✅
- But it **won't work for seq2seq** (sentence-level translation). That would need a decoder loop.
- **Missing from spec**: Gradient Accumulation and OOM recovery logic.
- **Missing**: `interrupted.ckpt` save on KeyboardInterrupt.

### 5. Inference — Single-Class Decoding
[predictor.py](file:///g:/PythonProjects/_for_classes/Sign2TextAI/tools/universal-ml-v4/src/inference/predictor.py)
- `predict_batch` uses `argmax(preds, dim=-1)` → single class prediction.
- This matches word-level classification ✅ but not seq2seq.

### 6. ASL Processor — Generic Parquet Copier
[asl.py](file:///g:/PythonProjects/_for_classes/Sign2TextAI/tools/universal-ml-v4/src/data/processors/asl.py)
- `ASLProcessor.process` simply reads Parquet shards and writes them as Arrow **without any transformation**.
- No keypoint extraction, no gloss/label column mapping, no schema enforcement.
- For real use, it needs to know your actual Parquet schema (column names for keypoints, glosses, splits).

### 7. Data Validator — Incomplete NaN Check
[validator.py](file:///g:/PythonProjects/_for_classes/Sign2TextAI/tools/universal-ml-v4/src/data/processors/validator.py)
- Checks for Python `None` values, **not** `float('nan')` or `torch.isnan()`.
- Shape check only works if the Arrow file has a `shape` column.

### 8. Visualization — No Skeleton Connections Defined
[plotter.py](file:///g:/PythonProjects/_for_classes/Sign2TextAI/tools/universal-ml-v4/src/visualization/plotter.py)
- `PosePlotter` defaults to `connections = []` — no lines drawn without config.
- For ASL, you'll need the **86-point MediaPipe skeleton connection list**.

### 9. Tokenizer — Uses Tiny Test Model
[scan.py](file:///g:/PythonProjects/_for_classes/Sign2TextAI/tools/universal-ml-v4/src/data/scan.py)
- `DatasetScanJob` defaults to `hf-internal-testing/tiny-random-gpt2` tokenizer.
- For ASL word-level, you probably want a **simple word→ID mapping** (gloss vocabulary), not a GPT-2 subword tokenizer.

---

## ✅ Fully Implemented & Real Code (No Issues)

| Step | Module | Status |
|---|---|---|
| 8 | `PosePlotter` + `GIFMaker` | ✅ Real OpenCV/imageio code |
| 9 | `RuntimeLoaderBlock` + `StitchingSampler` + `collate_fn` | ✅ Real DataLoader with padding/masking |
| 9 | `ThroughputProbeBlock` | ✅ Real passthrough timer |
| 10 | `DatasetScanJob` | ✅ Real Welford scan + tokenizer save |
| 13 | `ModelBuilder` (auto-dimensioning, partial weights, freeze) | ✅ Real dry-run builder |
| 13 | `LossFactory` + `CompositeLoss` | ✅ Real weighted multi-loss |
| 14 | `CheckpointManager` (best/last tracking) | ✅ Real |
| 14 | `UnifiedLogger` (Console + TensorBoard) | ✅ Real multi-backend |
| 14 | `WarmupScheduler` + `get_scheduler` | ✅ Real cosine/multistep + warmup |
| 14 | `DeepLearningRunner` (full train/val loop with AMP) | ✅ Real training loop |
| 15 | `JobScheduler` (dependency resolution, strict mode) | ✅ Real (in `queue.py`) |
| 16 | `InferencePredictor` | ✅ Real (classification-style) |
| 16 | `ModelExporter` (ONNX export) | ✅ Real |

---

## 🔧 Action Items for ASL Word-Level Training

Priority order for getting to a working ASL training run:

1. **Wire `train.py`** to actually instantiate `DeepLearningRunner` (uncomment + connect loaders)
2. **Define ASL config** in `defaults.yaml`: skeleton connections, tokenizer=gloss vocab, model layers
3. **Implement real `STGCNBlock`** with 86-point adjacency matrix (or use a simpler architecture first)
4. **Create gloss vocabulary** mapping (word → integer ID) instead of GPT-2 tokenizer
5. **Add Top-K Accuracy** metric
6. **Fix CLI test failures** (set `PYTHONPATH` in subprocess env)
7. **Fix `DataValidator`** NaN detection to use `math.isnan()` or tensor checks
