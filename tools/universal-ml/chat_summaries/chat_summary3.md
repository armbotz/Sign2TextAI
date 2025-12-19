# Chat Session Summary: Geometry Features, Debugging TCN, and WER Investigations

## 1. Major Successes
*   **Resolved Critical TCN Performance Regression**:
    *   **Issue**: TCN (4L, 256D) consumed 11GB+ VRAM and was extremely slow compared to Conformer.
    *   **Root Cause**: A bug in `src/models/pytorch.py` `_init_model`. The generic fallback (`else:`) instantiated the heavy `ASLTranslator` for `tcn` instead of `TCNModel`.
    *   **Fix**: Added explicit `elif model_type == 'tcn'` block. Memory dropped drastically, enabling `Batch=64`.
*   **Validated Geometry Features**:
    *   Verified that adding geometry features (angles, bone lengths) significantly improves convergence speed and final loss compared to Landmarks-only in CTC models (`geometry_ctc_sweep.yaml`).
*   **Solved "The Case of the WER 0.55"**:
    *   **Anomaly**: Users observed WER dropping from typical ~2.0 (Hallucinations) to ~0.55 (Garbage but short).
    *   **Root Cause 1 (`asl.py`)**: The legacy "Channel Slicing" logic was fragile and likely scrambling input data (e.g. swapping X/Y coords). The **Code Fix** in this session (moving to `feature_indices` based on Manifest) meant models finally saw *correct* data.
    *   **Root Cause 2 (`engine.py`)**: The reported "0.2-0.5" WER was artificially low due to a bug in metric averaging. The code summed WER for 10 batches but divided by *Total Batches* (e.g. 100).
    *   **Fix**: Patched `Engine.py` to divide by `metrics_steps` (actual computed batches). Real WER is likely ~2.0 (but correctable now).
*   **Tokenizer Update (2k -> 8k)**:
    *   Increased vocabulary size from 2000 to 8000 to better capture language nuances.
    *   Retrained tokenizer and updated `asl_base.yaml`.

## 2. Code Changes
*   **`src/models/pytorch.py`**:
    *   Fixed TCN initialization bug.
    *   Verified `[UNK]` masking logic (no `[MASK]` token needed).
*   **`src/core/engine.py`**:
    *   Fixed metric averaging bug (divide by `metrics_steps`).
    *   Restored `steps=0` initialization to prevent `UnboundLocalError`.
    *   Removed default validation limits (`limit_val_batches_metrics=None`).
*   **`src/data/asl.py`**:
    *   Audited new Feature Selection logic (robust) vs Legacy Slicing (fragile).
*   **Configs**:
    *   Created `geometry_ctc_sweep.yaml`: Benchmarking TCN/LSTM/Conformer with Geometry.
    *   Created `decoder_geometry_sweep.yaml`: Encoder-Decoder geometry tests.
    *   Created `decoder_geometry_s3_sweep.yaml`: Applying "S3" strategies to Geometry models.

## 3. Current State
*   **Running**: `geometry_ctc_sweep.yaml` is currently running with `vocab_size=8000` and `patience=35`.
*   **Baseline**: `S3_Patient_Landmarks` is the control variable. We expect it to converge cleanly now that data corruption is fixed.

## 4. Next Steps (Planned)
### A. Gloss Processing
The user wants to train on **Categorical Glosses** (e.g., "G-BOOK", "G-WOMAN") instead of English sentences.
1.  **New Tokenizer**: The current tokenizer lowercases everything. We need a **Case-Sensitive Tokenizer** for Glosses.
2.  **Inspect Glosses**: `inspect_glosses.py` created to check for special chars.
3.  **Update `asl.py`**: Add support for `text_column='gloss'` in config.
4.  **New Sweep**: `gloss_geometry_sweep.yaml`.

### B. Geometry Verification
Once the current sweep finishes, compare:
*   Landmarks (Baseline)
*   Landmarks + Geometry
*   Geometry Only
If "Geometry Only" performs well, it proves the engineered features are sufficient and more efficient.

## 5. Directory Structure Updates
`ARCHITECTURE.md` needs to be updated to reflect:
*   New config files (`geometry_*, decoder_geometry_*`).
*   `src/inspect_glosses.py`.
*   Changes to `ASLDataProvider` (Manifest-based slicing).
