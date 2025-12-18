# ASL Data Processing Architecture

This module implements a modular data processing pipeline designed to transform raw Mediapipe landmarks into clean, model-ready features for Sign Language Translation.

## Core Concepts

### 1. The Pipeline (`src/core/pipeline.py`)
The pipeline is a sequential chain of **Processors**. Each processor takes a data dictionary, modifies it (e.g., adds features, normalizes coordinates), and passes it to the next step.

- **Input**: Raw dictionary with `keypoints` (Time, Landmarks, Channels).
- **Config**: Defined in YAML (e.g., `configs/pipeline.yaml`).
- **Execution**: Processors are dynamically loaded based on the configuration.

### 2. The Writer (`src/core/writer.py`)
Responsible for saving processed data to disk in **Parquet Shards**.
- **Buffering**: Accumulates samples in memory.
- **Sharding**: Writes to `train_data_XXXX.parquet` when buffer is full (e.g., 200MB).
- **Manifest**: On close, generates `dataset_manifest.json` containing metadata (input dimensions, channel names).

## Processors

### Imputation (`src/processors/imputation.py`)
Handles missing data (NaNs) or zero-values using Linear Interpolation.
- **Method**: Linear interpolation followed by backward/forward fill.
- **Goal**: Fix "jitter" caused by dropped frames.

### Resampling (`src/processors/resampling.py`)
Interpolates the keypoint sequence to a fixed frame rate (e.g., 10 FPS).
-   **Method**: Linear Interpolation.
-   **Goal**: Standardize temporal resolution and reduce data size.

### Feature Selection (`src/processors/selection.py`)
Reduces the noisy 543 Mediapipe landmarks to a focused subset of ~86 landmarks.
- **Holistic Subset**:
    - **Face**: 36 landmarks (Brows, Eyes, Lips, Contour).
    - **Pose**: 8 landmarks (Shoulders, Elbows, Wrists, Hips).
    - **Hands**: 42 landmarks (All 21 per hand).
- **Input Dim**: 543 -> 86.

### Normalization (`src/processors/normalization.py`)
Makes the data invariant to camera position, scale, and varying body shapes.
- **Rotation Agnostic**: Corrects for camera tilt by aligning the torso vertically.
- **Scaling**: Resizes the skeleton based on torso height (90th percentile robust statistic).
- **Centering**: Centers the skeleton on the neck.
- **Output**: 2D Coordinates (X, Y). Z-axis is dropped.

### Geometry (`src/processors/geometry.py`)
Computes invariant geometric features to capture structural semantics.
-   **Bone Vectors**: Difference vectors between connected joints (T, N_bones, 2).
    -   *Topology*: Limbs (Pose), Finger Chains (Hands), Star Topology (Face -> Nose).
-   **Joint Angles**: Cosine similarity between adjacent bone vectors (Pose/Hands).
-   **Interactions**: Relative vectors for critical pairs (Wrist-Wrist, Wrist-Nose).
-   **Output**: Adds geometric vector to the feature set.

### Kinematics (`src/processors/kinematics.py`)
Computes temporal derivatives to capture motion dynamics.
- **Velocity**: First derivative of position.
- **Acceleration**: Second derivative (if enabled).
- **Channels**: `[X, Y, VX, VY, AX, AY, Confidence]`.
- **Masking**: Zeroes out derivatives if confidence is low to prevent noise ampification.

## Outputs

The pipeline produces a folder (e.g., `data/processed_data`) containing:

1.  **Parquet Shards**: `train_data_0000.parquet`, `train_data_0001.parquet`...
    -   Schema: `[video_id, sentence, keypoints (flattened), length]`
2.  **Manifest**: `dataset_manifest.json`
    -   Describes the dataset structure for downstream models.
    -   Example:
        ```json
        {
            "input_dim": 804,
            "fps": 10,
            "feature_structure": { ... }
        }
        ```
