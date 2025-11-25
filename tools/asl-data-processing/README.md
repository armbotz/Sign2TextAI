# ASL Data Processing Tool

This tool is responsible for cleaning, normalizing, and optimizing the raw Google ASL Finger Spelling dataset for training.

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

### 2. Feature Selection (543 -> 92 Landmarks)
We reduce the input size by ~83% by keeping only the "Grammar Subset" of the face and the essential body parts.

| Body Part | Original Count | Selected Count | Indices (Fact Check) |
| :--- | :--- | :--- | :--- |
| **Pose** | 33 | **8** | `11-12` (Shoulders), `13-16` (Elbows/Wrists), `23-24` (Hips). We drop Nose (`0`) and Legs/Feet. |
| **Face** | 468 | **42** | **Brows**: `336, 296...` (Left), `107, 66...` (Right)<br>**Eyes**: `362, 263...` (Left), `33, 133...` (Right)<br>**Lips**: `61, 291` (Corners), `37, 0, 267` (Upper), `17, 84...` (Lower)<br>**Oval**: `152, 10, 234, 454` (Chin, Forehead, Cheeks). |
| **Left Hand** | 21 | **21** | All points kept (`501-521`). |
| **Right Hand** | 21 | **21** | All points kept (`522-542`). |

**Total Features**: $92 \text{ landmarks} \times 2 \text{ coords (X, Y)} = 184 \text{ features}$.

### 3. Normalization (Robustness)
1.  **Center on Neck**: We calculate the midpoint of the Shoulders (`Index 11` and `12`) and subtract it from all points.
    -   **Why?** The Nose is unstable during head nodding/tilting. The Neck (torso) is a much more stable anchor for ASL.
2.  **Scale by Shoulders**: We divide all coordinates by the shoulder width.
3.  **Drop Z-Axis**: We keep only **X and Y**.
    -   **Why?** The Z-coordinate from webcams is synthetic and noisy. Dropping it reduces tensor size by 33% and improves Transformer stability.

## Configuration
Check `configs/preprocessing_train.yaml` to adjust:
-   `target_fps`: Target frames per second (default: 10).
-   `num_workers`: Number of CPU cores to use (default: 4).
