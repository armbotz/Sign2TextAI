# Refinement & ASL Training Plan

This plan addresses the critical blockers identified in `docs/verification_report.md` using the source of truth in `docs/data/data_documentation.md`.

## Phase 1: Fixing Critical Blockers - COMPLETED

### 1.1 Data Preparation (Blocker 1 & 2)
- [x] **`src/data/processors/asl.py`**: Implemented real logic to parse nested MediaPipe Parquet files.
- [x] **Landmark Selection**: Configured the 86-point selection (8 pose, 36 face, 42 hands).
- [x] **Zero-fill Handling**: Implemented zero-filling for missing hand data as per documentation.
- [x] **Split Management**: Added logic to process train/val/test splits based on CSV files.
- [x] **Config Paths**: Updated `config/asl_mlp_test.yaml` to point to new `data/training_ready/asl_citizen_arrow/` paths.

### 1.2 Training Infrastructure (Blocker 3 & 4)
- [x] **`scripts/train.py`**: Wired data loading pipeline (Source -> Adapter -> Loader -> Runner).
- [x] **Automated ETL**: Added logic to `train.py` to run the processor automatically if Arrow files are missing.
- [x] **DeepLearningRunner**: Verified and enhanced the runner with interrupt saving and pooling logic.
- [x] **Registry**: Registered `RuntimeDataAdapter` for modular instantiation.

## Phase 2: ASL Specialization - COMPLETED

### 2.1 Metrics & Vocabulary
- [x] **`src/model/metrics.py`**: Implemented `TopKAccuracy` metric.
- [x] **Gloss Vocabulary**: Created `GlossTokenizer` support in `src/data/tokenizer.py`.

### 2.2 Visualization
- [x] **Skeleton Connections**: Defined 86-point MediaPipe connections in `config/connections.yaml`.

## Next Steps: Real Data Testing

### Step 1: Run Training
Run the MLP test on real ASL Citizen data. This will trigger the ETL process first.
```powershell
$env:PYTHONPATH="."; .venv\Scripts\python scripts/train.py --config config/asl_mlp_test.yaml
```

### Step 2: Verification
- Monitor TensorBoard logs.
- Check `experiments/asl_mlp_test/` for checkpoints and `.finished` marker.
- Use `PosePlotter` to verify augmented sanity check GIFs (if implemented in Runner setup).

## Timeline
1. **Current**: Infrastructure and ETL blockers resolved.
2. **Action**: User to initiate the first real training run.
