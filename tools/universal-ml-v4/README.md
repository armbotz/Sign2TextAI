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
```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -e ".[dev]"
```

### 2. Run Training
```powershell
$env:PYTHONPATH="."; .venv\Scripts\python scripts/train.py --config config/asl_signnet_v3.yaml
```
> On first run, the ASL Processor will convert raw Parquet keypoints → Arrow format (~10-15 min with 4 workers). Subsequent runs skip this if Arrow files exist.

### 3. Resume Training
If training is interrupted or you want to extend a run from a specific checkpoint:
```powershell
$env:PYTHONPATH="."; .venv\Scripts\python scripts/train.py --config config\asl_signnet_v16a_ctr_conformer_best.yaml --resume experiments/2026-03-08/asl_signnet_v16a_ctr_v001/checkpoints/best_val_Accuracy.ckpt --eval_only


```
Restores model weights, optimizer state, and picks up from the last saved epoch.

### 3. Monitor with TensorBoard
```powershell
# View ALL experiments (grouped by date/version):
.venv\Scripts\tensorboard --logdir experiments/
# Or a specific day:
.venv\Scripts\tensorboard --logdir experiments/2026-02-20/
```
Then open http://localhost:6006 in your browser.

> Each training run creates a unique folder: `experiments/YYYY-MM-DD/name_vNNN/`

### 4. Run Benchmarks
```powershell
python scripts/benchmarks/cpu_throughput.py
```

### 5. Repository Analysis & Documentation
```powershell
# Auto-generate Markdown documentation for all active Neural Blocks based on internal PyTorch @register dictionary
$env:PYTHONPATH="."; .venv\Scripts\python scripts/data_analysis/dump_registry.py

# Documentation for the philosophy of each script is located in g:\PythonProjects\_for_classes\Sign2TextAI\tools\universal-ml-v4\docs\scripts
# For example, see docs/scripts/analyze_model_errors.md for detailed breakdown of diagnostic columns.

# Cross-Model Error Diagnostics: Identify Top-1 identical ASL failures across experimental models
$env:PYTHONPATH="."; .venv\Scripts\python scripts/analyze_model_errors.py --config [CONFIG] --checkpoints [CKPT1] [CKPT2]

# Auto-extract Semantic Overlaps (Synonyms) via high confidence Softmax collision mapping
$env:PYTHONPATH="."; .venv\Scripts\python scripts/data_analysis/find_synonyms.py

### 6. Phase 15: Sequence Translation Continuous Pre-Training Setup
```powershell
# Build the unified vocabulary combining ASL Citizen + novel How2Sign continuous glosses
$env:PYTHONPATH="."; .venv\Scripts\python scripts/data_analysis/build_union_vocab.py

# Perform PyTorch Weight Surgery: Transplant 80% V12 accuracy parameters into expanded continuous arrays
$env:PYTHONPATH="."; .venv\Scripts\python scripts/testing_builds/graft_v12_weights.py

# Mathematically prove the checkpoint graft was valid via `--eval_only` testing isolated accuracy
$env:PYTHONPATH="."; .venv\Scripts\python scripts/train.py --config config/asl_signnet_v12_grafted.yaml --resume experiments/[YYYY-MM-DD]/asl_signnet_v12_v002/checkpoints/v12_union_vocab_init.ckpt --eval_only
```

## Project Structure
- `src/core`: Nervous system (Config, Registry, System Governance).
- `src/data`: Modular pipeline cells (Sources, Sinks, Adapters, Augmentation).
- `src/model`: Dynamic model construction and layer library.
- `src/engine`: High-performance execution loops and checkpointing.
- `src/inference`: Predictor and model export utilities.

## Documentation
See the `docs/` folder for detailed implementation reports, architectural diagrams, and the project roadmap.
