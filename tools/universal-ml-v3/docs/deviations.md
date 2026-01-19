# Implementation Deviations Report

**Date:** 2026-01-19
**Scope:** Step 3 (Offline Data Processing) & Step 3.5 (Fixes)

## Critical Issues (Blockers)

### 1. Missing Labels in Arrow Cache
**Severity:** HIGH
**Location:** `src/data/processors/asl.py`
**Description:** 
The `ASLCitizenProcessor.process()` method reads the CSV splits to locate video files but **fails to extract and save the text labels (gloss/translation)** into the output Arrow file. The current schema is only `["video_id", "features"]`.
**Impact:** 
- The `ScanJob` cannot train the Tokenizer (no text data available).
- The future `DataLoader` will not be able to provide target labels for training.
**Requirement:** `Story: Offline Data Processor` -> "Must write directly to a .arrow file... to create a memory-mappable cache." (implicitly includes targets).

### 2. ScanJob Missing Tokenizer Training
**Severity:** HIGH
**Location:** `src/data/scan.py`
**Description:** 
The `ScanJob.run()` method correctly computes Welford statistics for the features but **completely omits the Tokenizer training logic**.
**Impact:** 
- `vocab.json` is not generated.
- The pipeline cannot proceed to the Modeling phase.
**Requirement:** `Story: Dataset Scan Job` -> "Train the Tokenizer on the text corpus".

## Major Deviations

### 3. Tokenizer Implementation
**Severity:** MEDIUM
**Location:** `src/data/tokenizer.py`
**Description:** 
The implementation uses a custom `SimpleTokenizer` (basic char/word split) instead of the required **HuggingFace Tokenizers** wrapper.
**Impact:** 
- Loss of subword BPE efficiency.
- Potential performance degradation on larger vocabularies.
**Requirement:** `Story: Shared Tokenizer & Scaler Logic` -> "Wrapper around HuggingFace Tokenizers (Rust)".

### 4. Config Typo
**Severity:** LOW
**Location:** `src/core/config.py`
**Description:** 
The `AppConfig` class defines the `training` field twice:
```python
    training: TrainingConfig
    training: TrainingConfig # Duplicate
```
**Impact:** Pydantic might handle it, but it's unclean code.

## Minor Gaps (Deferred?)

### 5. Missing Hardware Governance
**Severity:** MEDIUM
**Location:** `src/core/system.py`, `src/data/loader.py` (future)
**Description:** 
- `WorkerInit` for correct seeding of multiprocessing workers is missing.
- Explicit GC collection hooks between jobs are missing.
**Requirement:** `Story: Hardware Governance & Optimization`.

## Recommendation
The **Missing Labels** issue must be fixed immediately. The `ASLCitizenProcessor` must read the 'Gloss' or 'Text' column from the CSVs and store it in the Arrow table (e.g., column `text` or `labels`). Consequently, `ScanJob` must be updated to read this column and train the tokenizer.
