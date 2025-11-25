# Universal ML Framework - Master Plan

## 1. Project Overview
**Goal**: Create a robust, modular, and highly optimized Machine Learning framework capable of handling diverse tasks (Sequence, Tabular, Vision) with a focus on reproducibility, reporting, and ease of use.
**Current Focus**: Prioritize the ASL (Sequence-to-Text) pipeline while establishing the architectural foundation for future expansions (Intrusion Detection, Wildfire Prediction).

## 2. Architecture Principles
- **Separation of Concerns (SoC)**: Strict isolation between Data Loading, Model Architecture, Training Logic, and Reporting.
- **Configuration Driven**: All aspects of an experiment (model params, data paths, training hyperparameters) must be defined in a config file.
- **Reproducibility**: Every run must be reproducible. Configs and random seeds are versioned.
- **Agnostic Design**: The core training loop should not know *what* it is training (image vs text), only that it receives tensors and returns metrics.

## 3. Directory Structure
```
tools/universal-ml/
├── .venv/                 # Dedicated virtual environment (managed by uv/pip)
├── config/                # Configuration files (Hydra or Structured YAML)
│   ├── model/             # Model-specific configs (e.g., tcn.yaml, lstm.yaml)
│   ├── data/              # Dataset-specific configs (e.g., asl.yaml)
│   └── trainer/           # Training loop configs (e.g., debug.yaml, a100.yaml)
├── data/                  # Local dataset storage (gitignored)
├── reports/               # Generated artifacts (logs, checkpoints, html reports)
├── src/
│   ├── core/              # The "Engine"
│   │   ├── engine.py      # Main Event Loop (Train/Val)
│   │   ├── state.py       # Global State Tracker (Step, Epoch, Best Metrics)
│   │   └── device.py      # Device Management (CUDA/CPU)
│   ├── data/              # Data Layer
│   │   ├── base.py        # Abstract Base Class for DataProviders
│   │   └── sequence.py    # ASL/Sequence Implementation
│   ├── models/            # Model Layer
│   │   ├── base.py        # Abstract Base Class for ModelAdapters
│   │   └── pytorch.py     # PyTorch Adapter (wraps nn.Module)
│   └── utils/             # Utilities
│       ├── config.py      # Config Loading & Validation
│       ├── logging.py     # TensorBoard & Console Logging
│       └── report.py      # HTML Report Generator
├── plan.md                # This file (Living Document)
├── pyproject.toml         # Dependency Management
└── README.md              # Quick Start Guide
```

## 4. Implementation Phases

### Phase 1: Foundation (Current Status: **Pending**)
**Goal**: Establish the environment and configuration system.
- [ ] **Project Setup**: Create folder structure, `pyproject.toml`, and `.gitignore`.
- [ ] **Environment**: Setup virtual environment with PyTorch and core dependencies.
- [ ] **Configuration**: Implement a robust configuration loader (likely using `OmegaConf` or `Hydra`) that supports overrides and composition.
- [ ] **Logging**: Setup basic logging infrastructure (Console + File).

### Phase 2: Core Abstractions
**Goal**: Define the "Contracts" (Interfaces) for the system.
- [ ] **BaseDataProvider**: Define methods `get_train_loader()`, `get_val_loader()`, `get_preprocessor()`.
- [ ] **BaseModelAdapter**: Define methods `train_step()`, `val_step()`, `save()`, `load()`.
- [ ] **Dummy Implementation**: Create a "Hello World" provider and adapter (e.g., learning `y=2x` on CPU) to validate the engine without heavy dependencies.
- [ ] **Training Engine**: Implement the main loop that orchestrates the Provider and Adapter.

### Phase 3: ASL Migration (The "Meat")
**Goal**: Port the existing ASL logic into the new framework.
- [ ] **SequenceDataProvider**: Port `src/dataset.py` logic. Implement efficient data loading and padding.
- [ ] **PyTorchAdapter**: Implement the generic PyTorch wrapper that handles `.to(device)`, `backward()`, and `optimizer.step()`.
- [ ] **Model Port**: Move `TCN` and `LSTM` code into the new structure.
- [ ] **Parity Check**: Run a training session and verify loss curves match the old codebase.

### Phase 4: Reporting & Optimization
**Goal**: Make it production-ready.
- [ ] **TensorBoard**: Integrate rich metric logging.
- [ ] **HTML Reports**: Generate post-run summaries.
- [ ] **Checkpointing**: Implement "Smart Save" (Model + Config + Preprocessor).
- [ ] **Optimization**: Add mixed precision (AMP) and `num_workers` tuning.

### Phase 5: Future Expansions (Backlog)
- [ ] **TabularDataProvider**: For Intrusion Detection (XGBoost support).
- [ ] **VisionDataProvider**: For Wildfire Detection (CNNs).
- [ ] **Distributed Training**: Support for DDP (Multi-GPU).

## 6. Reliability & Testing strategy
To prevent wasted compute time, the framework will include a strict **Sanity Check Protocol**:
- **Debug Mode (`--debug`)**:
    - Forces `num_epochs=1`, `limit_train_batches=1`, `limit_val_batches=1`.
    - Verifies the entire loop (Forward -> Backward -> Metric -> Log -> Save -> Load) in < 10 seconds.
    - Uses synthetic data if real data is missing.
- **Unit Tests**:
    - We will write `pytest` tests for the Core Engine to ensure state transitions work correctly.

## 7. Next Steps
Once this plan is approved, we will begin **Phase 1: Foundation**.
