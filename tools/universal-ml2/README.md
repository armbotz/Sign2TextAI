# Universal ML v2

## Pipeline Documentation (docs/)
**Definition**: Describes the generic capabilities of the engine.

**Audience**: A developer wanting to build any model (not just ASL).

### Trigger Rules (When to Update)
*   **New Architecture**: You add a new class to `src/modeling/layers/` (e.g., `TransformerBlock`).
    *   *Action*: Update `docs/adding_modules.md` with the new registry name.
*   **New Data Logic**: You change how `ParquetDataset` reads files.
    *   *Action*: Update `docs/architecture.md` regarding data formatting requirements.
*   **Config Schema Change**: You add a new field to the global `defaults/config.yaml`.
    *   *Action*: Document the field in `docs/api_reference.md`.

---

This is the **Universal Machine Learning Pipeline V2**, designed as a modular "Lego-kit" for sequence modeling. 

## Philosophy
*   **Artifact Store Pattern**: Every run is a self-contained product.
*   **Test-Driven Development (TDD)**: We write tests before implementation.
*   **Modular Design**: Decoupled Data, Modeling, and Engine.

## Setup

### Prerequisites
*   Python 3.10+
*   Windows (Recommended for this specific setup)
*   CUDA Toolkit 11.8 (or compatible)

### Installation

1.  **Create Virtual Environment**:
    ```powershell
    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    ```

2.  **Install PyTorch (CUDA 11.8)**:
    ```powershell
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
    ```

3.  **Install Project Dependencies**:
    ```powershell
    pip install -e .[dev]
    ```

## Directory Structure
*   `src/`: Source code
*   `tests/`: Pytype tests
*   `config/`: YAML configurations
*   `scripts/`: Entry points
*   `experiments/`: Output artifacts (Ignored by git)
*   `data/`: Input datasets (Ignored by git)

```powershell
python -m pytest
```

## Running Experiments

### 1. Test Run (Sanity Check)
Run a single-epoch test to verify data loading and pipeline integrity.
```powershell
python scripts/sweep.py config=config/sweeps/test_run.yaml
```

### 2. Visualize Results
Launch Tensorboard to view loss curves and metrics.
```powershell
tensorboard --logdir=experiments/
```

