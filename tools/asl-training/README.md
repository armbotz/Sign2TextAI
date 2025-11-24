# ASL Training Tools

Tools for preprocessing ASL data and training ML models.

## Setup

```powershell
cd tools/asl-training
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .
```

## Preprocessing

Convert raw Parquet keypoints (from `asl-pipeline2`) into sharded, training-ready Parquet files.

**Features:**
*   **Parallel Processing**: Uses multiple workers for speed.
*   **Resampling**: Downsamples video to target FPS (e.g., 10fps).
*   **Resumability**: Skips already processed videos.
*   **Sharding**: Groups sentences into large Parquet files (e.g., 500MB).

```powershell
python -m src.preprocess --config configs/preprocessing_train.yaml
```

## Data Schema

The output Parquet shards (`data/processed_data/*.parquet`) contain the training-ready data:

| Column | Type | Description |
| :--- | :--- | :--- |
| `video_id` | `string` | Unique identifier for the video. |
| `sentence` | `string` | The target text label. |
| `keypoints` | `List<float32>` | Flattened tensor of landmarks. |
| `mask` | `List<int8>` | Flattened availability mask. |
| `length` | `int32` | Number of frames (`T`). |

### Keypoints Explanation
The `keypoints` column is a flattened array of shape `(T * 1629)`.
*   **Per Frame**: 543 landmarks * 3 coordinates (x, y, z) = 1629 values.
*   **Landmarks**: 33 Pose + 468 Face + 21 Left Hand + 21 Right Hand.
*   **Imputation**: Missing values are replaced with `0.0`.

### Mask Explanation
The `mask` column is a flattened array of shape `(T * 4)`.
*   **Per Frame**: 4 binary values `[Pose, Face, Left_Hand, Right_Hand]`.
*   `1` indicates the component is present, `0` indicates it is missing/padded.

## Training

### 1. Install Dependencies (CUDA Required)
The training script requires **PyTorch with CUDA support**. Please install the version matching your system (e.g., CUDA 11.8 or 12.1).

```powershell
# Example for CUDA 11.8
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install tensorboard
```

### 2. Run Training
```powershell
python -m src.train --config configs/training.yaml
```

### 3. Monitor Progress
We use **TensorBoard** for live visualization of Loss and Accuracy.
Open a new terminal and run:
```powershell
tensorboard --logdir runs/
```
Then open your browser to [http://localhost:6006](http://localhost:6006).

## Metrics Explanation

We use standard speech-to-text metrics to evaluate the model:

### CER (Character Error Rate)
*   **Definition**: The percentage of characters that are incorrect.
*   **Formula**: `(Substitutions + Deletions + Insertions) / Total Characters`
*   **Interpretation**:
    *   `0.0` = Perfect match.
    *   `0.1` = 10% of characters are wrong.
    *   `> 1.0` = The model is outputting more errors than there are characters in the text (common in early training).

### WER (Word Error Rate)
*   **Definition**: The percentage of words that are incorrect.
*   **Formula**: `(Substitutions + Deletions + Insertions) / Total Words`
*   **Interpretation**:
    *   Usually **higher than CER** because one wrong letter makes the whole word wrong.
    *   Example: "Hello" -> "Hullo" is 20% CER (1/5) but 100% WER (1/1).

## Roadmap

*   [x] **Preprocessing**: Data slicing, resampling, and sharding.
*   [x] **ML Model**: Bi-LSTM + CTC Baseline.
*   [ ] **Evaluation**: WER/CER calculation script.
