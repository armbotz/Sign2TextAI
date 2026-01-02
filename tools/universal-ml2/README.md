# Universal ML v2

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

## Running Tests
```powershell
pytest tests/
```
