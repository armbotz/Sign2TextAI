# ASL Data Processing Architecture

This document describes the architecture of the `asl-data-processing` tool, which is responsible for converting raw MediaPipe keypoints into training-ready Parquet shards.

## 1. System Overview

The system is designed as a **Batch Processing Pipeline** that ingests raw video data (parquet) and label files (TSV/CSV), applies a sequence of transformations, and outputs sharded Parquet files optimized for training.

### Data Flow
```mermaid
graph LR
    Raw[Raw Keypoints .parquet] --> Loader[load_video_parquet]
    Labels[Labels .csv] --> Grouper[Group by Video]
    
    subgraph "Worker Process (per Video)"
        Loader --> Slicer[Slice Sentence Segment]
        Slicer --> Imputer[Imputation (NaN fill)]
        Imputer --> Resampler[Resample to Target FPS]
        Resampler --> Selector[Feature Selection (543 -> 92)]
        Selector --> Normalizer[Rotation Normalization]
        Normalizer --> Kinematics[Kinematic Features (v, a)]
        Kinematics --> Assembler[Concat Features]
    end
    
    Assembler --> Writer[ShardWriter]
    Writer --> Shards[Output Shards .parquet]
```

## 2. Directory Structure

```text
tools/asl-data-processing/
├── configs/                # YAML Configuration files
├── src/
│   ├── preprocess.py       # Main Entry Point & Orchestrator
│   ├── config.py           # Configuration Loading Logic
│   ├── imputation.py       # Missing data handling
│   ├── feature_selection.py# Selecting relevant landmarks (Hands, Pose, Face)
│   ├── normalization.py    # Rotation/Scale normalization
│   ├── kinematics.py       # Velocity/Acceleration computation
│   └── ...
└── ARCHITECTURE.md         # This file
```

## 3. Key Components

### 3.1. The Orchestrator (`src/preprocess.py`)
*   **Responsibility**:
    *   Loads configuration.
    *   Validates existing output (resumability).
    *   Groups tasks by Video ID to minimize I/O (reading raw parquet once per video).
    *   Manages Multiprocessing Pool.
    *   Writes output shards using `ShardWriter`.

### 3.2. Processing Components
These classes encapsulate specific transformation logic. Currently, they are instantiated directly in `preprocess.py`.

*   **Imputer (`src/imputation.py`)**: Fills missing values (NaNs) using linear interpolation.
*   **FeatureSelector (`src/feature_selection.py`)**: Reduces the 543 MediaPipe landmarks to a relevant subset (e.g., 86 points: Hands + Pose + Lips).
*   **RotationNormalizer (`src/normalization.py`)**: Aligns the skeleton to a canonical pose (e.g., centering shoulders, rotating to face forward) to make the data invariant to camera angle.
*   **Kinematics (`src/kinematics.py`)**: Computes derivatives (Velocity, Acceleration) to capture motion dynamics.

### 3.3. Configuration (`src/config.py`)
*   **Responsibility**: Maps YAML files to a structured `Config` dataclass.
*   **Key Sections**:
    *   `paths`: Input/Output locations.
    *   `processing`: Parameters like `target_fps`, `num_workers`.

## 4. Configuration Reference

### 4.1. Processing (`processing`)

| Key | Default | Description |
| :--- | :--- | :--- |
| `target_fps` | `None` | If set (e.g., `30`), resamples data to this FPS. If `None`, keeps native FPS. |
| `num_workers` | `4` | Number of parallel processes. |
| `shard_size_mb` | `200` | Target size for output Parquet shards. |
| `limit` | `None` | (Debug) Process only the first N sentences. |

## 5. Future Roadmap (Refactoring Goals)

The current implementation hardcodes the pipeline steps (`Imputer` -> `Selector` -> `Normalizer` -> `Kinematics`). The goal is to move towards a **Configurable Pipeline** where:
1.  **Modular Processors**: Each step is a generic "Processor" class.
2.  **Config-Driven**: The YAML defines *which* processors to run and in *what order*.
3.  **Multiple Outputs**: Ability to produce different feature sets (e.g., "Coords Only", "Coords + Kinematics") from the same run.
