# ASL Data Processing Tool

This tool is responsible for cleaning, normalizing, and optimizing the raw Google ASL Finger Spelling dataset for training.

📄 **[View Data Quality Report](report.md)**: Summary of dataset statistics, outliers, and validation metrics.

## Usage

Assume you are in the `tools/asl-data-processing` directory:

### 1. Quick Start (Test Run)
Run this to process a small subset (5 videos) and generate the **Dataset Manifest**. This is required before running any model sweeps if you haven't processed the full dataset.

```bash
# Windows
python src/main.py --config configs/pipeline_test.yaml
```

### 2. Full Processing (Train Split)
Processes the entire dataset. This takes significantly longer (~2 hours).

```bash
# Windows
python src/main.py --config configs/pipeline_test.yaml
# Note: Create/Use 'configs/pipeline.yaml' for full run settings (remove 'limit: 5')
```

### 3. Pre-defined Configurations
- `configs/pipeline_test.yaml`: Fast test (~1 min). Generates `processed_data_test` and `dataset_manifest.json`.
- `configs/preprocessing_train.yaml`: Standard training config.
- `configs/preprocessing_val.yaml`: Standard validation config.

## Outputs
The pipeline generates:
1.  **Parquet Shards**: `train_data_XXXX.parquet`
2.  **Dataset Manifest**: `dataset_manifest.json` (Required for Universal ML to know input dimensions).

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

## Data Cleaning & Analysis Tools

We have developed a suite of tools to analyze dataset quality, outliers, and tokenization feasibility.

### 1. Sentence Length Analysis (`check_lengths.py`)
Checks for "Semantic Outliers" (sentences that are too long or too short for their word count).

```bash
.venv/Scripts/python src/check_lengths.py --dir ../../data/processed_data --csv ../../data/How2Sign/train_raw_videos/how2sign_realigned_train.csv --threshold 3.0
```
-   **Output**: Lists sentences where `Duration > 3.0 * Expected`.
-   **Findings**: ~1% of data is "garbage" (excessive padding).

### 2. Cleaning Strategy Simulation (`analyze_cleaning.py`)
Simulates different cleaning strategies (Drop vs Trim) and Tokenizer types (Char vs BPE).

```bash
.venv/Scripts/python src/analyze_cleaning.py --config configs/cleaning_analysis.yaml --dir ../../data/processed_data
```
-   **Output**: Tables showing % data lost for each threshold and % of "Impossible" samples (Frames < Tokens).
-   **Findings**: 
    -   **Character Tokenizer**: 82% failure rate (Impossible to align).
    -   **BPE Tokenizer**: 0.8% failure rate (Feasible).
    -   **Recommendation**: Drop samples where `Duration > 3.0x Expected` or `Duration < 0.33x Expected`.

### 3. Vocabulary Analysis (`analyze_vocab.py`)
Analyzes the feasibility of a Word-Level tokenizer.

```bash
.venv/Scripts/python src/analyze_vocab.py --dir ../../data/processed_data
```
-   **Output**: Vocab size and alignment feasibility.
-   **Findings**: Word-level is feasible (99.5%) but Vocab Size (16k) is too large for this dataset size.

### 4. Train BPE Tokenizer (`train_bpe.py`)
Trains a Byte-Pair Encoding (BPE) tokenizer on the dataset.

```bash
.venv/Scripts/python src/train_bpe.py --dir ../../data/processed_data --vocab_size 3000 --out tokenizer.json
```
-   **Output**: A `tokenizer.json` file ready for use with HuggingFace `tokenizers` library.
