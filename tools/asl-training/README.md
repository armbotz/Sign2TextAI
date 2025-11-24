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

## Roadmap

*   [x] **Preprocessing**: Data slicing, resampling, and sharding.
*   [ ] **ML Model**: Training loop and model architecture (Coming Next).
