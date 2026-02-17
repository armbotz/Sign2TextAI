# Universal ML v4: Cellular Architecture

A modular, config-driven machine learning pipeline for skeletal pose data, designed for high-performance training on consumer hardware.

## Key Features
- **Cellular Pipeline**: Build complex data workflows by chaining independent "Blocks" in YAML.
- **Universal Registry**: Config-driven instantiation of models, data blocks, and losses.
- **Skeletal Focus**: First-class support for MediaPipe holistic keypoints and spatio-temporal (ST-GCN) models.
- **Consumer Optimized**: Automated VRAM calibration, AMP, and efficient multi-core data loading for Windows.
- **Strict Integrity**: Post-processing data validation and experiment ledger for total reproducibility.

## Quick Start

### 1. Installation
```bash
pip install -e .
```

### 2. Prepare Data
```bash
python scripts/train.py --config config/prep_data.yaml
```

### 3. Run Training
```bash
python scripts/train.py --config config/baseline.yaml
```

### 4. Run Benchmarks
```bash
python scripts/benchmarks/cpu_throughput.py
```

## Project Structure
- `src/core`: Nervous system (Config, Registry, System Governance).
- `src/data`: Modular pipeline cells (Sources, Sinks, Adapters, Augmentation).
- `src/model`: Dynamic model construction and layer library.
- `src/engine`: High-performance execution loops and checkpointing.
- `src/inference`: Predictor and model export utilities.

## Documentation
See the `docs/` folder for detailed implementation reports, architectural diagrams, and the project roadmap.
