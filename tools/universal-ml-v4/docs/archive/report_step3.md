# Step 3 Implementation Report: Data Block Interface & Proteins

This report details the implementation of Step 3, which establishes the foundational data structures and the modular processing interface for the Universal ML v4 pipeline.

## Accomplishments

### 1. Data Proteins (Types)
- **File**: `src/core/types.py`
- **Implementation**: Defined standard dataclasses for data exchange between blocks:
    - `VideoMetadata`: Encapsulates source video information (path, gloss, split, etc.).
    - `Sample`: The primary unit of data containing keypoint tensors and text labels.
    - `Batch`: A collection of Samples collated into tensors for model training.
- **Validation**: Implemented `validate_sample` to enforce schema adherence for both dictionary and object inputs.

### 2. Abstract Block Interface
- **File**: `src/core/block.py`
- **Implementation**: Established the `Block` base class with the following contract:
    - `configure(config)`: For block-specific configuration.
    - `process(data)`: The core transformation logic (abstract).
    - `get_state()` / `load_state()`: For managing learnable parameters or metadata (e.g., vocabularies).
- **Pipeline Logic**: Implemented `PipelineBlock`, allowing multiple `Block` instances to be chained together sequentially, fulfilling the "Cellular" architecture vision.

### 3. File Source Block
- **File**: `src/data/blocks/sources.py`
- **Implementation**: Created the first concrete block, `FileSourceBlock`, which:
    - Scans a directory for files matching a specific glob pattern.
    - Ensures deterministic processing by sorting file paths.
    - Yields standard data envelopes for downstream blocks.
- **Registry Integration**: Registered `FileSourceBlock` (along with stubs for `LegacyV3SourceBlock` and `ArrowSourceBlock`) into the `blocks` registry for config-driven instantiation.

## Verification
- **Test Suite**: Developed and executed comprehensive tests:
    - `tests/src/core/test_types.py`: Verified dataclass instantiation and schema validation.
    - `tests/src/core/test_block.py`: Confirmed abstract class enforcement and pipeline chaining logic.
    - `tests/src/data/blocks/test_sources.py`: Validated deterministic file scanning and glob filtering.
- **Results**: All 13 relevant tests passed (with 4 future-dated tests skipped as planned).

## Conclusion
Step 3 is complete. The project now has a robust, modular interface for building complex data pipelines. We are ready to proceed to **Step 4: Data Logic Libraries (Tokenizer, Scaler)**.
