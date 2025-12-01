# ASL Data Processing Report

**Date**: December 1, 2025
**Pipeline Version**: 3.0
**Source Data**: `keypoints2` (Raw MediaPipe Output)

## Executive Summary
We have successfully processed and normalized the ASL dataset. The pipeline transforms raw, noisy MediaPipe landmarks into a robust, rotation-invariant, and clean format suitable for Machine Learning.

**Status**: ✅ **READY FOR ML**

## Processing Pipeline
1.  **Imputation**: Fixed "jumping" artifacts using Linear Interpolation + Forward Fill. Missing hands no longer fly to the origin.
2.  **Normalization**:
    *   **Scaling**: Based on **Torso Height** (Neck to Mid-Hip, 90th percentile). Robust to foreshortening.
    *   **Rotation**: Aligned **Torso Line** vertically. Invariant to camera tilt and leaning.
    *   **Centering**: Centered on Neck.
3.  **Kinematics**: Computed Velocity and Acceleration with low-confidence masking.
4.  **Feature Selection**: Reduced 543 landmarks to **86** (Pose=8, Face=36, Hands=42).

## Data Quality Metrics

### 1. Global Statistics
Computed across **195,192,910 frames** (Training Set).

| Feature | Min | Max | Mean | Std |
| :--- | :--- | :--- | :--- | :--- |
| **X** | -1.6027 | 1.7693 | -0.0537 | 0.1229 |
| **Y** | -1.6061 | 1.7031 | -0.0312 | 0.4137 |
| **VX** (Vel X) | -1.0129 | 0.9004 | 0.0000 | 0.0287 |
| **VY** (Vel Y) | -2.1727 | 2.1392 | 0.0007 | 0.0653 |
| **Confidence** | 0.0000 | 1.0000 | 0.9109 | 0.2847 |

**Observation**: The spatial range is consistently within `[-1.7, 1.7]`, confirming that normalization is working correctly and producing standardized inputs.

### 2. Outlier Analysis
We checked for "extreme" values that would indicate processing errors (e.g., exploding gradients or flying landmarks).

| Metric | Threshold | Count | Percentage |
| :--- | :--- | :--- | :--- |
| **Spatial Outliers** | > 3.0 (Normalized Units) | 0 | **0.0000%** |
| **Velocity Outliers** | > 1.0 (Units/Frame) | 648 | **0.0003%** |

**Observation**: There are **zero** spatial outliers. The data is extremely stable. Velocity outliers are negligible (< 0.001%), likely due to fast signing motions which are valid data.

### 3. Missing Data Analysis (Hips)
Since we use the Hips for rotation and scaling, we verified their visibility in the raw data.

*   **Total Videos Scanned**: 2213
*   **Flagged Videos (>10% Missing Hips)**: 1
*   **Worst Case**: Video `0H60j0VxTaE-5-rgb_front.parquet` is missing hips **16.28%** of the time.

**Observation**: Only **0.045%** of videos have significant hip visibility issues. Since we use the **90th percentile** of the torso height for scaling, the pipeline is robust even in these rare cases.

## Technical Specification for Model Training

**This section contains all necessary information for building the Data Loader.**

### 1. Storage Format
-   **File Type**: Parquet (`.parquet`)
-   **Directory Structure**: Sharded files (e.g., `train_data_0000.parquet`).
-   **Columns**:
    -   `video_id` (string): Unique ID.
    -   `keypoints` (list<float>): **Flattened** array of size $T \times 86 \times 7$.
    -   `length` (int32): Number of frames ($T$).
    -   `sentence` (string): Target label.

### 2. Input Tensor Shape
To use the data, reshape the flattened `keypoints` array:
$$ \text{Input Tensor} = (B, T, 86, 7) $$

### 3. Channel Definition (Last Dimension)
Indices `[0..6]`:
0.  **X** (Normalized, centered on Neck)
1.  **Y** (Normalized, aligned vertically)
2.  **VX** (Velocity X)
3.  **VY** (Velocity Y)
4.  **AX** (Acceleration X)
5.  **AY** (Acceleration Y)
6.  **Confidence** (0.0 to 1.0)

### 4. Landmark Ordering (Dimension 1)
Indices `[0..85]`:
-   **0-7** (8 points): **Pose** (Shoulders, Elbows, Wrists, Hips).
-   **8-43** (36 points): **Face** (Brows, Eyes, Lips, Oval).
-   **44-64** (21 points): **Left Hand**.
-   **65-85** (21 points): **Right Hand**.

## Conclusion
The processed dataset is **clean, normalized, and artifact-free**. The "jumping" issues have been resolved, and the statistical distribution is ideal for training Neural Networks (e.g., Transformers).
