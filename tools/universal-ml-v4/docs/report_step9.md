# Step 9 Implementation Report: The Runtime Loader

This report details the implementation of Step 9, which provides the high-performance data loading infrastructure for the Universal ML v4 pipeline.

## Accomplishments

### 1. DataLoader Logic
- **File**: `src/data/loader.py`
- **Collate Function**: Implemented a robust `collate_fn` that handles variable-length sequences by padding keypoints and tokens to the maximum length within each batch. It also generates masks (`kp_mask`, `token_mask`) for downstream model attention mechanisms.
- **Stitching Sampler**: Developed the `StitchingSampler`, a custom PyTorch sampler that enables "virtual sample" creation by randomly pairing dataset indices. This is a core feature for temporal augmentation and sequence concatenation.

### 2. Runtime Loader Block
- **File**: `src/data/blocks/loader.py`
- **Cell Integration**: Implemented `RuntimeLoaderBlock`, which wraps a `SourceBlock` and an `Adapter` into a standard PyTorch `DataLoader`.
- **On-the-fly Transformation**: Created `BlockDataset`, an internal wrapper that applies the `Adapter` logic and "Stitching" transformations during the `__getitem__` call, ensuring that data is processed in parallel by worker processes.
- **Windows Optimization**: Configured the loader with `persistent_workers=True` and `pin_memory` support to maximize throughput on Windows hardware.

### 3. Throughput Probe Block
- **File**: `src/data/blocks/probe.py`
- **Performance Monitoring**: Created a passthrough block that calculates and logs items-per-second (FPS). This cell can be inserted at any point in the YAML-defined pipeline to diagnose processing bottlenecks.

## Verification
- **Test Suite**: Developed and executed integration tests:
    - `tests/src/data/blocks/test_loader.py`: Verified that the loader correctly batches items, applies padding, and successfully performs on-the-fly sample stitching.
    - `tests/src/data/blocks/test_probe.py`: Confirmed the accuracy of throughput measurements and ensured the passthrough logic is non-destructive.
- **Results**: All 4 tests passed successfully.

## Conclusion
Step 9 is complete. The project now has a fully functional, config-driven data loading engine capable of complex augmentation and efficient multi-core processing. We are ready to proceed to **Step 10: Dataset Scan Job**.
