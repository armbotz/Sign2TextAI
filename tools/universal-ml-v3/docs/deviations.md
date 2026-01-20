# Implementation Deviations Report

**Date:** 2026-01-19
**Scope:** Step 3 (Offline Data Processing) & Step 3.5 (Fixes)

## Resolved Issues (Step 3.6)

### 1. Missing Labels in Arrow Cache (RESOLVED)
- **Fix:** `ASLCitizenProcessor` now reads the 'Gloss' column from splits and stores it in a `text` column in the Arrow file.
- **Verification:** `tests/data/test_processors.py::test_asl_merge_logic` confirms labels are preserved.

### 2. ScanJob Missing Tokenizer Training (RESOLVED)
- **Fix:** `ScanJob` detects the `text` column and trains the `BPETokenizer` on the iterator.
- **Verification:** `tests/data/test_processors.py::test_scan_job` confirms `tokenizer.json` is generated.

### 3. Tokenizer Implementation (RESOLVED)
- **Fix:** Replaced `SimpleTokenizer` with `ByteLevelBPETokenizer` from the `tokenizers` library (HuggingFace).

## Remaining Issues

### 4. Config Typo (LOW)
**Severity:** LOW
**Location:** `src/core/config.py`
**Description:** 
The `AppConfig` class defines the `training` field twice.
```python
class AppConfig(BaseModel):
    training: TrainingConfig
    training: TrainingConfig # Duplicate
```
**Impact:** Harmless (Python class dict overwrites it), but sloppy.

## Future Considerations (Step 4+)

### 5. Tokenizer Domain Coverage
**Observation:** Currently, `ScanJob` trains the BPE tokenizer *only* on ASL Citizen glosses.
**Risk:** When moving to How2Sign (English sentences), the vocabulary might be insufficient.
**Strategy:** For Step 4/5, consider loading a pretrained English tokenizer (e.g., GPT-2) instead of training from scratch, or ensure the BPE training corpus includes general English text.

### 6. Hardware Governance (Deferred)
**Status:** Still missing `WorkerInit` and GC hooks. Must be addressed in **Step 4 (Runtime Loader)**.