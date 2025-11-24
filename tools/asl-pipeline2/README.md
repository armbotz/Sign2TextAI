# ASL Pipeline 2.0

A high-performance, resumable pipeline for processing ASL video datasets into MediaPipe keypoints (Parquet format).

## Features

*   **Worker Pool Architecture**: Efficient CPU utilization.
*   **Resumable**: Tracks progress and skips completed videos.
*   **Compressed Output**: Stores keypoints in efficient Parquet files.
*   **Visual Verification**: Built-in tools to overlay processed data on videos.

## Setup

1.  **Prerequisites**: Python 3.11+
2.  **Installation**:
    ```powershell
    cd tools/asl-pipeline2
    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    pip install -e .
    ```

## Usage

### 1. Configuration
Edit `configs/how2sign_train.yaml` to set your data paths and worker limits.

### 2. Run Pipeline
```powershell
python -m asl_pipeline2.main --config configs/how2sign_train.yaml
```

### 3. Verification
Run a smoke test on a single video to verify output quality:
```powershell
python -m asl_pipeline2.main --test-one --config configs/how2sign_train.yaml
```
This will generate a debug video in `data/keypoints2/overlays/`.

**Verify a processed Parquet file:**
To verify a specific video that has already been processed (without stopping the main pipeline):
```powershell
python -m asl_pipeline2.verify_parquet --video="<video_name_no_ext>" --config configs/how2sign_train.yaml
```
Example:
```powershell
python -m asl_pipeline2.verify_parquet --video="D9kXrUDRKu8-5-rgb_front" --config configs/how2sign_train.yaml
```

## Data Schema

The output Parquet files (`data/keypoints2/video_keypoints/*.parquet`) use a nested schema for efficiency. Each row represents one video frame.

| Column | Type | Description |
| :--- | :--- | :--- |
| `frame_index` | `uint32` | 0-based index of the frame in the video. |
| `timestamp` | `float32` | Timestamp in seconds (calculated from FPS). |
| `pose` | `List<Struct>` | List of pose landmarks. |
| `face` | `List<Struct>` | List of face mesh landmarks. |
| `left_hand` | `List<Struct>` | List of left hand landmarks. |
| `right_hand` | `List<Struct>` | List of right hand landmarks. |

Each landmark struct contains:
*   `x` (`float16`): Normalized X coordinate [0.0, 1.0].
*   `y` (`float16`): Normalized Y coordinate [0.0, 1.0].
*   `z` (`float16`): Normalized Z depth (relative to root).

