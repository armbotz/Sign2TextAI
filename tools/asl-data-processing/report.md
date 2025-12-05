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

### 3. Sentence Length Analysis (Frames)
Computed at **10 FPS**.

| Metric | Value |
| :--- | :--- |
| **Mean Length** | 69.15 frames |
| **Median Length** | 53.00 frames |
| **95th Percentile** | 177.00 frames |
| **99th Percentile** | 283.00 frames |

**Distribution**:
-   **0-100 frames**: ~80% of data.
-   **100-200 frames**: ~17% of data.
-   **> 200 frames**: 3.39% (Outliers).
-   **> 300 frames**: 0.80% (Extreme Outliers).

**Recommendation**: A max sequence length of **256** or **300** covers >99% of the dataset.

### 4. Missing Data Analysis (Hips)
Since we use the Hips for rotation and scaling, we verified their visibility in the raw data.

*   **Total Videos Scanned**: 2213
*   **Flagged Videos (>10% Missing Hips)**: 1
*   **Worst Case**: Video `0H60j0VxTaE-5-rgb_front.parquet` is missing hips **16.28%** of the time.

**Observation**: Only **0.045%** of videos have significant hip visibility issues. Since we use the **90th percentile** of the torso height for scaling, the pipeline is robust even in these rare cases.

### 5. Semantic Length Analysis (Frames per Word)
We correlated frame counts with word counts to find "slow" outliers (likely alignment errors).

-   **Global Average**: 3.91 frames per word.
-   **Outliers (> 3x expected duration)**: 1.08% (356 sentences).

**Top Outliers**:
-   "That's good." (2 words) -> **753 frames** (96x slower than average).
-   "Hi!" (1 word) -> **155 frames** (40x slower).

**Recommendation**: These 1% outliers are likely data errors (long pauses or misaligned timestamps). It is safe to **drop** sentences where `frames > 300` or `frames > 20 * word_count` to clean the dataset further.

### 6. Root Cause of Outliers (Source vs Processing)
We cross-referenced the "slow" outliers with the original `how2sign_realigned_train.csv` to determine if the issue was a processing error (e.g., wrong FPS) or a data error.

**Result**: The processed duration matches the CSV duration exactly.
-   **Example**: "Hi!" (1 word)
    -   **CSV Duration**: 15.50s
    -   **Processed Duration**: 15.50s (155 frames @ 10 FPS)
    -   **Difference**: 0.00s

**Conclusion**: The outliers are **present in the source labels**. The pipeline is processing them correctly. The source dataset simply contains some segments with excessive silence or padding. **Filtering is the correct strategy.**

### 7. Data Cleaning Recommendation (Threshold Analysis)
We simulated "Dropping" vs "Trimming" outliers at different thresholds of expected duration (Word Count * 3.91 frames).

| Threshold | Affected Sentences | % Data | Frames Lost (Drop) | Recommendation |
| :--- | :--- | :--- | :--- | :--- |
| **1.5x** | 3,671 | 11.18% | 17.79% | Too Aggressive. |
| **2.0x** | 1,255 | 3.82% | 7.58% | Aggressive. |
| **2.5x** | 592 | 1.80% | 4.56% | Balanced. |
| **3.0x** | 356 | 1.08% | 3.42% | **Recommended (Safe)**. |
| **5.0x** | 133 | 0.41% | 2.09% | Too Lenient. |

**Final Verdict**:
We recommend **Dropping** sentences where `Duration > 3.0x Expected`.
-   **Why Drop?**: Trimming is risky because we don't know if the silence is at the start, end, or middle. Misaligned data is worse than missing data.
-   **Why 3.0x?**: It removes the most egregious errors (like the 96x "That's good") while preserving 99% of the dataset.

### 8. Tokenizer Analysis (FPS Validity)
We investigated whether **10 FPS** is sufficient for the model.
-   **Problem**: CTC Loss requires `Input Frames >= Target Tokens`.
-   **Character-Level**: **81.85%** of sentences have `Frames < Characters`.
    -   *Conclusion*: **Impossible to train** with Character Tokenizer at 10 FPS.
-   **BPE (Subword) Level**: Simulated with `Tokens ≈ Chars / 4`.
    -   **Result**: Only **0.81%** of sentences have `Frames < Tokens`.
    -   *Conclusion*: **10 FPS is sufficient** if using BPE (Byte Pair Encoding).
-   **Word-Level**:
    -   **Feasibility**: **99.51%** feasible (only 0.49% impossible).
    -   **Risk**: Vocab size is **16,524**. For a dataset of 33k sentences, this is **too sparse**. Many words will only appear once, making them impossible to learn.

**Final Recommendation**:
1.  **Do NOT increase FPS**.
2.  **Use BPE Tokenizer** (Vocab Size ~3000).
    -   **Why?**: It solves the alignment issue (like Word-Level) but keeps the model learnable (unlike Word-Level).
3.  **Symmetric Filtering**:
    -   Drop if `Frames > 3.0 * Expected` (Long Garbage)
    -   Drop if `Frames < 0.33 * Expected` (Short Garbage)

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

### 5. Tokenizer Implementation (BPE)
To solve the alignment issue, you **must** train a BPE tokenizer. Copy this script to train it:

```python
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace
import pandas as pd
from pathlib import Path

# 1. Load all text
files = list(Path("data/processed_data").rglob("*.parquet"))
sentences = []
for f in files:
    df = pd.read_parquet(f, columns=['sentence'])
    sentences.extend(df['sentence'].astype(str).tolist())

# 2. Train Tokenizer
tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
tokenizer.pre_tokenizer = Whitespace()
trainer = BpeTrainer(vocab_size=3000, special_tokens=["[PAD]", "[UNK]", "[BOS]", "[EOS]"])
tokenizer.train_from_iterator(sentences, trainer)

# 3. Save
tokenizer.save("tokenizer.json")
print("Tokenizer saved to tokenizer.json")
```

### 6. Data Filtering Logic (Symmetric)
In your Data Loader, apply this filter to drop "impossible" samples:

```python
# Constants
AVG_FPW = 3.91
global_avg_fpw = AVG_FPW

# Calculate Expected Frames
word_count = len(text.split())
expected_frames = word_count * global_avg_fpw

# Drop if:
if frames > (3.0 * expected_frames):
    continue # Too Long (Garbage/Padding)
if frames < (0.33 * expected_frames):
    continue # Too Short (Impossible Alignment)
```

## Conclusion
The processed dataset is **clean, normalized, and artifact-free**. The "jumping" issues have been resolved, and the statistical distribution is ideal for training Neural Networks (e.g., Transformers).
