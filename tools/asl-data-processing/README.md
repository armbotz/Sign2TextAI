# ASL Data Processing Tool

This tool is responsible for cleaning, normalizing, and optimizing the raw Google ASL Finger Spelling dataset for training.

📄 **[View Data Quality Report](report.md)**: Summary of dataset statistics, outliers, and validation metrics.

## Usage

Assume you are in the `tools/asl-data-processing` directory:

```bash
# Process Training Data
.venv/Scripts/python src/preprocess.py --config configs/preprocessing_train.yaml

# Process Validation Data
.venv/Scripts/python src/preprocess.py --config configs/preprocessing_val.yaml
```

## The Pipeline

The raw data contains 543 landmarks per frame (Hands, Face, Pose). This is noisy and redundant. Our pipeline transforms it into a clean, robust format:

### 1. Imputation (Fixing Jitter)
-   **Problem**: Raw data often has missing frames or uses "Nearest Neighbor" resampling, which causes jerky motion.
-   **Solution**: We use **Linear Interpolation**. If a frame is missing, we draw a smooth line between the previous and next frame to fill it in. This results in much smoother animation and gradients.

### 2. Feature Selection (543 -> 86 Landmarks)
We reduce the input size by ~84% by keeping only the "Grammar Subset" of the face and the essential body parts.

| Body Part | Original Count | Selected Count | Indices (Fact Check) |
| :--- | :--- | :--- | :--- |
| **Pose** | 33 | **8** | `11-12` (Shoulders), `13-16` (Elbows/Wrists), `23-24` (Hips). We drop Nose (`0`) and Legs/Feet. |
| **Face** | 468 | **36** | **Brows**: `336, 296...` (Left), `107, 66...` (Right)<br>**Eyes**: `362, 263...` (Left), `33, 133...` (Right)<br>**Lips**: `61, 291` (Corners), `37, 0, 267` (Upper), `17, 84...` (Lower)<br>**Oval**: `152, 10, 234, 454` (Chin, Forehead, Cheeks). |
| **Left Hand** | 21 | **21** | All points kept (`501-521`). |
| **Right Hand** | 21 | **21** | All points kept (`522-542`). |

**Total Features**: $86 \text{ landmarks} \times 2 \text{ coords (X, Y)} = 172 \text{ features}$.

### 3. Normalization (Rotation Agnostic)
1.  **Scale (NEW)**: We scale everything by the **Torso Height** (distance between Neck and Mid-Hip). We use the **90th percentile** of this height across the video to be robust against foreshortening.
2.  **Rotate (NEW)**: We align the **Torso Line** (Neck to Mid-Hip) vertically. This corrects for leaning and camera tilt.
3.  **Center**: We center the data on the **Neck** (midpoint of shoulders).
4.  **Drop Z-Axis**: We keep only **X and Y**.

### 4. Feature Engineering (Kinematics)
We augment the spatial data with temporal derivatives:
-   **Velocity**: $V_t = P_t - P_{t-1}$
-   **Acceleration**: $A_t = V_t - V_{t-1}$
-   **Masking**: If confidence is low (< 0.3), we force $V$ and $A$ to 0 to prevent noise spikes.

### 5. Final Output
**Shape**: `(Time, 86, 7)`
**Channels**: `[x, y, vx, vy, ax, ay, confidence]`

## Configuration
Check `configs/preprocessing_train.yaml` to adjust:
-   `target_fps`: Target frames per second (default: 10).
-   `num_workers`: Number of CPU cores to use (default: 4).

## Debugging

To visualize the pipeline output (including normalization, rotation, and kinematics) on a single video:

```bash
.venv/Scripts/python src/debug_pipeline.py --video path/to/video.parquet --out debug.mp4 --fps 10
```

**Arguments:**
-   `--video`: Path to the input parquet file.
-   `--out`: Path to save the output video (default: `debug_output.mp4`).
-   `--fps`: Target FPS for resampling (default: 10).
-   `--raw_video`: (Optional) Path to the original MP4 to show side-by-side. If omitted, it tries to find it automatically.

## Dataset Inspection

To verify the quality of the processed data (check for NaNs, Infs, and outliers):

```bash
.venv/Scripts/python src/sanity_check.py --dir ../../data/processed_data/train_shards
```

This will:
1.  Scan all parquet files in the directory.
2.  Compute global statistics (Min, Max, Mean, Std) for all features.
3.  Report the percentage of "outliers" (extreme values).

## Hip Visibility Check

To check the raw data for missing hip landmarks (critical for normalization):

```bash
.venv/Scripts/python src/inspect_hips.py --dir ../../data/keypoints2/train_video_keypoints --threshold 10
```

This will scan all raw parquet files and report any videos where the hips are missing for more than 10% of frames.
