# Implementation Deviations Report

**Date:** 2026-01-19
**Scope:** Step 3 (Offline Data Processing) & Step 3.5/3.6 (Fixes & Pivots)

## Resolved Issues (Step 3.6)

### 1. Missing Labels in Arrow Cache (RESOLVED)
- **Fix:** `ASLCitizenProcessor` now reads the 'Gloss' column from splits and stores it in a `text` column in the Arrow file.
- **Verification:** `tests/data/test_processors.py::test_asl_merge_logic` confirms labels are preserved.

### 2. ScanJob Missing Tokenizer Training (RESOLVED via PIVOT)
- **Fix/Pivot:** Instead of training a small BPE tokenizer on just the glosses, the system now defaults to loading a pre-trained tokenizer (`HuggingFaceTB/SmolLM2-135M-Instruct`) via `ScanJob` and `BPETokenizer`.
- **Justification:** This provides immediate support for English sentences (How2Sign) and robust handling of glosses without needing a custom training step. The `ScanJob` logic was updated to verify this tokenizer loads correctly.

### 3. Tokenizer Implementation (RESOLVED)
- **Fix:** `BPETokenizer` now wraps `transformers.AutoTokenizer` when a pretrained model is specified, falling back to `tokenizers.ByteLevelBPETokenizer` only if needed.

### 4. Config Typo (RESOLVED)
- **Fix:** The duplicate `training: TrainingConfig` field in `AppConfig` has been removed.

## New Deviations & Pivots (Step 3.6)

### 5. Pivot: Pre-trained Tokenizer Strategy
**Description:** 
The original plan was to train a custom tokenizer. We have pivoted to using `SmolLM2-135M-Instruct`'s tokenizer.
**Impact:** 
- **Pros:** Zero-shot support for English sentences; no "tokenizer training" step required during data prep; standardized vocab.
- **Cons:** Vocabulary size (49k) might be larger than needed for simple gloss tasks, but manageable.
- **Status:** Implemented in `defaults.yaml` and `src/data/tokenizer.py`.

### 6. Script: `make_dataset.py`
**Description:**
A new script `tools/universal-ml-v3/scripts/make_dataset.py` was created to orchestrate the Processor -> ScanJob flow.
**Assessment:**
- This script perfectly aligns with the "Offline Processing" epic. It effectively replaces the manual sequential running of tools and serves as the entry point for data preparation.
- **Verification:** It correctly loads the Pydantic config, initializes the processor, and runs the scan job.

## Remaining Minor Issues

### 7. Hardware Governance (Deferred)
**Status:** Still missing `WorkerInit` and GC hooks. Must be addressed in **Step 4 (Runtime Loader)**.

## Recommendation
The implementation is now **complete and correct** according to the revised plan (Pivot 1). The addition of `make_dataset.py` is a positive enhancement. 

**Action:** Commit the changes. The codebase is ready for Step 4 (Data Loading & Training Loop).
