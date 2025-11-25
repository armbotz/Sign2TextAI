# Universal ML Framework

A modular, configuration-driven Machine Learning framework designed for reproducibility and scalability.

## Features
-   **Modular Architecture**: Clean separation of Data, Model, and Engine.
-   **Configuration System**: Flexible YAML-based config with CLI overrides (OmegaConf).
-   **Advanced Logging**: Real-time TensorBoard metrics and rich console output.
-   **Reporting**: Auto-generated HTML reports for individual runs and batch sweeps.
-   **Optimization**: Automatic Mixed Precision (AMP) and optimized DataLoaders.
-   **Portability**: Supports loading data from local folders or Zip archives.

## Quick Start

### 1. Installation
```bash
cd tools/universal-ml
python -m venv .venv
.venv/Scripts/pip install -e .
```

### 2. Run a Training Job
```bash
# Run with default debug config
python src/main.py --config config/asl_debug.yaml
```

### 3. Run a Batch Sweep
```bash
# Run multiple experiments defined in a config
python src/sweep.py --config config/sweep_debug.yaml
```

## Documentation
-   **[Walkthrough](walkthrough.md)**: Detailed setup, configuration guide, and ASL pipeline tutorial.
-   **[Implementation Plan](plan.md)**: Original design document.

## Project Structure
-   `src/core`: Training engine and state management.
-   `src/data`: Data providers (ASL, Dummy).
-   `src/models`: Model adapters and architectures (TCN, LSTM).
-   `src/utils`: Logging, config, and reporting utilities.
