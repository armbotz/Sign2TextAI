# Universal ML v2

A modular, scalable machine learning framework designed for sequence modeling, capable of handling ASL, Stock Market, and Weather prediction tasks. It prioritizes replicability, strict configuration management, and hardware-aware resource usage (RAM/VRAM constraints).

## 🚀 Getting Started

### 1. Prerequisites
- Python 3.9+
- CUDA 11.8 (Recommended for the current environment)
- Just (Optional, for running task recipes)

### 2. Installation

Follow these steps to set up the environment:

**A. Create Virtual Environment**
```bash
python -m venv .venv
# Activate:
# Windows:
.venv\Scripts\activate
# Linux/Mac:
source .venv/bin/activate
```

**B. Install PyTorch (CUDA 11.8)**
*Note: We install PyTorch explicitly first to ensure the correct CUDA version.*
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

**C. Install Project Dependencies**
```bash
pip install -e .[dev]
```

### 3. Project Structure

- `src/`: Source code.
  - `core/`: System-level utilities (Registry, Config, IO).
  - `data/`: Data loading and preprocessing.
  - `modeling/`: Layers, Blocks, and Model Builders.
  - `engine/`: Training loops and runners.
  - `evaluation/`: Metrics and Dispatchers.
- `config/`: YAML configuration files.
- `scripts/`: Entry points (`train.py`, `sweep.py`).
- `tests/`: Pytest suite (Mirrors `src` structure).

### 4. Development Philosophy: Test-Driven Development (TDD)

We adopt a **"Test First"** workflow. Before writing new functional code, write a failing test in `tests/` that defines the expected behavior.

**Running Tests:**
```bash
pytest
```

## Documentation
- [Architecture Overview](docs/architecture.md)
- [Adding New Modules](docs/adding_modules.md)
- [API Reference](docs/api_reference.md)
